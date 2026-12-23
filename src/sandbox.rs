//! Пісочниця для програм, які написала модель: ядро Linux дозволяє їм лише рахувати.
//!
//! - Landlock: читати можна тільки перелічені теки (Python і системні бібліотеки), писати — лише в робочу;
//! - seccomp: немає мережі, нових процесів, сигналів іншим програмам і зміни прав на файли.
//!
//! Прав адміністратора й сторонніх програм не треба. Де ядро цього не вміє (не Linux, Linux до 6.2),
//! [`Sandbox::new`] повертає помилку, і код не запускається зовсім.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Result;

#[derive(Debug)]
pub(crate) struct Sandbox {
    /// Теки й файли, які програма може читати; решта диска для неї закрита.
    read: Vec<PathBuf>,
    /// Єдина тека, куди програма може писати.
    work: PathBuf,
    #[cfg(target_os = "linux")]
    filters: std::sync::Arc<[seccompiler::BpfProgram; 2]>,
}

/// Потрібне самому Python і бібліотекам. Тут немає ні домашньої теки, ні `/proc`.
const SYSTEM: &[&str] = &["/usr", "/lib", "/lib64", "/bin", "/etc", "/sys/devices/system/cpu", "/proc/cpuinfo", "/proc/meminfo"];
const DEVICES: &[&str] = &["/dev/null", "/dev/zero", "/dev/urandom", "/dev/random"];

#[cfg(target_os = "linux")]
mod linux {
    use std::collections::BTreeMap;
    use std::os::fd::{AsRawFd, OwnedFd};
    use std::os::unix::process::CommandExt;

    use anyhow::Context;
    use landlock::{
        path_beneath_rules, Access, AccessFs, AccessNet, CompatLevel, Compatible, Ruleset, RulesetAttr, RulesetCreatedAttr, Scope, ABI,
    };
    use seccompiler::{BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompFilter, SeccompRule};

    use super::*;

    fn filter(rules: BTreeMap<i64, Vec<SeccompRule>>, errno: i32) -> Result<BpfProgram> {
        let arch = std::env::consts::ARCH.try_into().context("пісочниця не підтримує цей процесор")?;
        Ok(SeccompFilter::new(rules, SeccompAction::Allow, SeccompAction::Errno(errno as u32), arch)?.try_into()?)
    }

    pub(super) fn filters() -> Result<[BpfProgram; 2]> {
        let mut denied = vec![
            // Мережа, зокрема через io_uring.
            libc::SYS_socket, libc::SYS_connect, libc::SYS_bind, libc::SYS_io_uring_setup,
            // Інші програми: сигнали, пам'ять, вихід із групи процесів, яку зупиняє тайм-аут.
            libc::SYS_kill, libc::SYS_tkill, libc::SYS_tgkill, libc::SYS_rt_sigqueueinfo, libc::SYS_rt_tgsigqueueinfo, libc::SYS_pidfd_send_signal,
            libc::SYS_ptrace, libc::SYS_process_vm_readv, libc::SYS_process_vm_writev, libc::SYS_setsid, libc::SYS_setpgid,
            // Landlock не стежить за правами, власником і часом файлів.
            libc::SYS_fchmod, libc::SYS_fchmodat, libc::SYS_fchmodat2, libc::SYS_fchown, libc::SYS_fchownat, libc::SYS_utimensat,
            libc::SYS_setxattr, libc::SYS_lsetxattr, libc::SYS_fsetxattr, libc::SYS_removexattr, libc::SYS_lremovexattr, libc::SYS_fremovexattr,
            // Рідкісні частини ядра, де найчастіше знаходять вразливості.
            libc::SYS_unshare, libc::SYS_setns, libc::SYS_mount, libc::SYS_bpf, libc::SYS_perf_event_open, libc::SYS_userfaultfd,
            libc::SYS_keyctl, libc::SYS_add_key, libc::SYS_request_key,
        ];
        #[cfg(target_arch = "x86_64")]
        denied.extend([
            libc::SYS_fork, libc::SYS_vfork, libc::SYS_chmod, libc::SYS_chown, libc::SYS_lchown, libc::SYS_utime, libc::SYS_utimes, libc::SYS_futimesat,
        ]);
        let mut rules: BTreeMap<i64, Vec<SeccompRule>> = denied.into_iter().map(|call| (call, vec![])).collect();
        // Потоки потрібні бібліотекам, а нові процеси — ні.
        let process = SeccompCondition::new(0, SeccompCmpArgLen::Dword, SeccompCmpOp::MaskedEq(libc::CLONE_THREAD as u64), 0)?;
        rules.insert(libc::SYS_clone, vec![SeccompRule::new(vec![process])?]);
        // Ліміти можна міняти лише собі.
        let other = SeccompCondition::new(0, SeccompCmpArgLen::Dword, SeccompCmpOp::Ne, 0)?;
        rules.insert(libc::SYS_prlimit64, vec![SeccompRule::new(vec![other])?]);
        // Аргументів clone3 фільтр не бачить. З ENOSYS glibc переходить на звичайний clone.
        let clone3 = BTreeMap::from([(libc::SYS_clone3, vec![])]);
        Ok([filter(rules, libc::EPERM)?, filter(clone3, libc::ENOSYS)?])
    }

    /// Готує правила в батьківському процесі: між fork і exec виділяти пам'ять не можна.
    pub(super) fn rules(sandbox: &Sandbox) -> Result<OwnedFd> {
        let ruleset = Ruleset::default()
            // Без ABI 3 програма могла б обрізати чужий файл, тож старіше ядро не підходить.
            .set_compatibility(CompatLevel::HardRequirement)
            .handle_access(AccessFs::from_all(ABI::V3))
            .context("ядро не підтримує Landlock (потрібен Linux 6.2 або новіший)")?
            .set_compatibility(CompatLevel::BestEffort)
            .handle_access(AccessFs::from_all(ABI::V5))?
            .handle_access(AccessNet::from_all(ABI::V4))?
            .scope(Scope::from_all(ABI::V6))?
            .create()?
            .add_rules(path_beneath_rules(sandbox.read.iter().map(PathBuf::as_path).chain(SYSTEM.iter().map(Path::new)), AccessFs::from_read(ABI::V5)))?
            .add_rules(path_beneath_rules(DEVICES, AccessFs::ReadFile | AccessFs::WriteFile))?
            .add_rules(path_beneath_rules([&sandbox.work], AccessFs::from_all(ABI::V5)))?;
        Option::<OwnedFd>::from(ruleset).context("ядро не створило правил Landlock")
    }

    pub(super) fn apply(sandbox: &Sandbox, command: &mut Command) -> Result<()> {
        let rules = rules(sandbox)?;
        let filters = sandbox.filters.clone();
        // SAFETY: між fork і exec виконуються лише системні виклики з готовими даними.
        unsafe {
            command.pre_exec(move || {
                let failed = || Err(std::io::Error::last_os_error());
                // Без дампа пам'яті на диск, якщо програма впаде.
                let none = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
                if libc::setrlimit(libc::RLIMIT_CORE, &none) != 0 || libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return failed();
                }
                if libc::syscall(libc::SYS_landlock_restrict_self, rules.as_raw_fd(), 0) != 0 {
                    return failed();
                }
                for filter in filters.iter() {
                    if seccompiler::apply_filter(filter).is_err() {
                        return failed();
                    }
                }
                Ok(())
            });
        }
        Ok(())
    }
}

impl Sandbox {
    pub(crate) fn new(read: Vec<PathBuf>, work: &Path) -> Result<Self> {
        #[cfg(target_os = "linux")]
        {
            let sandbox = Self { read, work: work.to_owned(), filters: std::sync::Arc::new(linux::filters()?) };
            linux::rules(&sandbox)?;
            Ok(sandbox)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (read, work);
            anyhow::bail!("пісочниця для програм працює лише в Linux")
        }
    }

    /// Обмежує команду, яку ще не запущено. Змінні середовища сервера (серед них буває код доступу) вона не отримає.
    pub(crate) fn apply(&self, command: &mut Command) -> Result<()> {
        command.env_clear().env("PATH", "/usr/bin:/bin").env("LANG", "C.UTF-8").env("HOME", &self.work).env("TMPDIR", &self.work);
        #[cfg(target_os = "linux")]
        linux::apply(self, command)?;
        Ok(())
    }
}
