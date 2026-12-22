//! Доступ до сервера з локальної мережі.
//!
//! Агент змінює файли й запускає команди, тому з інших пристроїв усі `/api/*` (крім `/api/hello`)
//! потребують коду доступу: `Authorization: Bearer <код>`. Програмам на цьому ж комп'ютері код не потрібен.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use rand::Rng;
use serde_json::{json, Value};

/// Без схожих між собою символів (0/O, 1/I/L): код вводять з екрана вручну.
const ALPHABET: &[u8] = b"23456789ABCDEFGHJKMNPQRSTUVWXYZ";
const CODE_LEN: usize = 8;
const MAX_FAILURES: u32 = 10;
const WINDOW: Duration = Duration::from_secs(60);

/// Звідки прийшов запит. Обробники отримують це через `Extension<Origin>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// Програма або вебчат на комп'ютері із сервером.
    Local,
    /// Інший пристрій, який назвав код доступу.
    Remote,
}

impl Origin {
    pub fn is_local(self) -> bool {
        self == Self::Local
    }
}

/// Код доступу й лічильник невдалих спроб. Без коду сервер слухає лише цей комп'ютер.
pub struct Access {
    code: Option<String>,
    addr: SocketAddr,
    failures: Mutex<HashMap<IpAddr, (u32, Instant)>>,
}

#[derive(Debug, PartialEq, Eq)]
enum Denied {
    Missing,
    Wrong,
    Blocked(Duration),
}

impl Access {
    pub fn new(code: Option<String>, addr: SocketAddr) -> Arc<Self> {
        Arc::new(Self { code, addr, failures: Mutex::default() })
    }

    fn check(&self, peer: IpAddr, headers: &HeaderMap, now: Instant) -> Result<Origin, Denied> {
        let Some(code) = &self.code else { return Ok(Origin::Local) };
        let peer = peer.to_canonical();
        // Host і Origin теж мають бути локальними, щоб чужий сайт у браузері на цьому комп'ютері
        // не отримав доступу без коду.
        if peer.is_loopback() && crate::github::check_local_request(headers).is_ok() {
            return Ok(Origin::Local);
        }
        let Some(value) = headers.get(header::AUTHORIZATION) else { return Err(Denied::Missing) };
        let given = value
            .to_str()
            .ok()
            .and_then(|v| v.split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, token)| normalize(token))
            .unwrap_or_default();

        let mut failures = self.failures.lock().unwrap_or_else(|e| e.into_inner());
        failures.retain(|_, (_, since)| now.duration_since(*since) < WINDOW);
        if let Some((count, since)) = failures.get(&peer) {
            if *count >= MAX_FAILURES {
                return Err(Denied::Blocked(WINDOW - now.duration_since(*since)));
            }
        }
        if same(&given, code) {
            failures.remove(&peer);
            return Ok(Origin::Remote);
        }
        failures.entry(peer).or_insert((0, now)).0 += 1;
        Err(Denied::Wrong)
    }

    /// Посилання для інших пристроїв, найімовірніше — першим. Щоразу перелічує мережі заново:
    /// комп'ютер міг під'єднатися до точки доступу вже після запуску сервера.
    fn urls(&self) -> Vec<String> {
        lan_ips(self.addr.ip()).into_iter().map(|ip| format!("http://{}", SocketAddr::new(ip, self.addr.port()))).collect()
    }

    /// Адреси, код і QR для термінала.
    pub fn banner(&self) -> Option<String> {
        let code = pretty(self.code.as_ref()?);
        let urls = self.urls();
        let mut out = format!("\nKerno доступний у локальній мережі.\nКод доступу: {code}\n");
        match urls.first() {
            Some(first) => {
                out += "Адреса для телефона чи іншого комп'ютера:\n";
                for url in &urls {
                    out += &format!("  {url}\n");
                }
                if let Ok(qr) = qrcode::QrCode::new(link(first, &code)) {
                    use qrcode::render::unicode::Dense1x2;
                    let image = qr.render::<Dense1x2>().dark_color(Dense1x2::Light).light_color(Dense1x2::Dark).build();
                    out += &format!("\nАбо наведіть камеру телефона на QR-код:\n\n{image}\n");
                }
            }
            None => out += "Мережу ще не знайдено. Під'єднайте комп'ютер до Wi-Fi, адреса з'явиться у вебчаті за кнопкою «Телефон».\n",
        }
        out += "Не передавайте код стороннім: з ним можна керувати агентом на цьому комп'ютері.\n";
        Some(out)
    }
}

/// Перевіряє код і передає обробнику `Origin`.
pub async fn guard(
    State(access): State<Arc<Access>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    mut request: Request,
    next: Next,
) -> Response {
    let (status, error, retry) = match access.check(peer.ip(), request.headers(), Instant::now()) {
        Ok(origin) => {
            request.extensions_mut().insert(origin);
            return next.run(request).await;
        }
        Err(Denied::Missing) => (StatusCode::UNAUTHORIZED, "Потрібен код доступу. Його показує сервер Kerno під час запуску.".to_string(), None),
        Err(Denied::Wrong) => (StatusCode::UNAUTHORIZED, "Неправильний код доступу.".to_string(), None),
        Err(Denied::Blocked(left)) => {
            let secs = left.as_secs() + 1;
            (StatusCode::TOO_MANY_REQUESTS, format!("Забагато неправильних кодів. Спробуйте через {secs} с."), Some(secs))
        }
    };
    let mut response = (status, Json(json!({ "error": error }))).into_response();
    if let Some(secs) = retry {
        response.headers_mut().insert(header::RETRY_AFTER, secs.into());
    } else {
        response.headers_mut().insert(header::WWW_AUTHENTICATE, header::HeaderValue::from_static("Bearer"));
    }
    response
}

/// `GET /api/hello`: за цією відповіддю клієнт впізнає сервер у мережі. Код не потрібен.
pub async fn hello(
    State(access): State<Arc<Access>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
) -> Json<Value> {
    let local = access.code.is_none()
        || (peer.ip().to_canonical().is_loopback() && crate::github::check_local_request(&headers).is_ok());
    Json(json!({
        "app": "kerno",
        "name": gethostname::gethostname().to_string_lossy(),
        "version": env!("CARGO_PKG_VERSION"),
        "auth": !local,
    }))
}

/// `GET /api/pairing`: код, адреси й QR для вебчату на комп'ютері із сервером.
pub async fn pairing(State(access): State<Arc<Access>>, Extension(origin): Extension<Origin>) -> Response {
    if !origin.is_local() {
        let error = json!({ "error": "Код видно лише на комп'ютері із сервером." });
        return (StatusCode::FORBIDDEN, Json(error)).into_response();
    }
    let Some(code) = access.code.as_deref().map(pretty) else {
        return Json(json!({ "lan": false })).into_response();
    };
    let urls = access.urls();
    let qr = urls.first().and_then(|url| qrcode::QrCode::new(link(url, &code)).ok()).map(|qr| {
        qr.render::<qrcode::render::svg::Color>().min_dimensions(220, 220).build()
    });
    ([(header::CACHE_CONTROL, "no-store")], Json(json!({ "lan": true, "code": code, "urls": urls, "qr_svg": qr }))).into_response()
}

fn link(url: &str, code: &str) -> String {
    format!("{url}/?token={code}")
}

/// Регістр, дефіси й пробіли не мають значення.
fn normalize(code: &str) -> String {
    code.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_uppercase()).collect()
}

fn pretty(code: &str) -> String {
    code.as_bytes().chunks(4).map(String::from_utf8_lossy).collect::<Vec<_>>().join("-")
}

/// Порівняння, час якого не залежить від того, скільки символів збіглося.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |diff, (x, y)| diff | (x ^ y)) == 0
}

/// Код із параметра або з файлу. Файл створюється один раз, щоб телефон не вводив код після кожного запуску.
pub fn load_code(explicit: Option<&str>, file: &Path, renew: bool) -> Result<String> {
    let valid = |code: &str| code.len() >= CODE_LEN;
    if let Some(raw) = explicit {
        let code = normalize(raw);
        anyhow::ensure!(valid(&code), "код доступу має містити щонайменше {CODE_LEN} латинських літер або цифр");
        return Ok(code);
    }
    if !renew {
        match std::fs::read_to_string(file) {
            Ok(raw) => {
                let code = normalize(&raw);
                anyhow::ensure!(valid(&code), "у {} немає коду доступу; створіть новий через --new-access-code", file.display());
                return Ok(code);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("не вдалося прочитати {}", file.display())),
        }
    }
    let mut rng = rand::rng();
    let code: String = (0..CODE_LEN).map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char).collect();
    save(file, &pretty(&code)).with_context(|| format!("не вдалося зберегти код доступу в {}", file.display()))?;
    Ok(code)
}

/// Новий файл замість старого, на Unix доступний лише власнику.
fn save(file: &Path, code: &str) -> Result<()> {
    use std::io::Write;
    let dir = file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    writeln!(temp, "{code}")?;
    temp.persist(file)?;
    Ok(())
}

fn lan_ips(bound: IpAddr) -> Vec<IpAddr> {
    if !bound.is_unspecified() {
        return vec![bound];
    }
    // Адреса, з якої комп'ютер виходить у мережу. UDP connect лише вибирає маршрут і нічого не надсилає.
    let main = std::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))
        .and_then(|s| s.connect((Ipv4Addr::new(192, 0, 2, 1), 9)).and_then(|_| s.local_addr()))
        .map(|a| a.ip())
        .ok();
    let mut ips: Vec<IpAddr> = if_addrs::get_if_addrs()
        .unwrap_or_default()
        .into_iter()
        .filter(|i| !i.is_loopback() && !is_virtual(&i.name))
        .map(|i| i.ip())
        .filter(|ip| matches!(ip, IpAddr::V4(v4) if !v4.is_link_local()))
        .collect();
    ips.sort_by_key(|ip| (Some(*ip) != main, *ip));
    ips.dedup();
    ips
}

/// Мости контейнерів і віртуальних машин: телефон до них не дістанеться.
fn is_virtual(name: &str) -> bool {
    ["docker", "br-", "veth", "virbr", "vmnet", "vboxnet", "vEthernet"].iter().any(|p| name.starts_with(p))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PHONE: IpAddr = IpAddr::V4(Ipv4Addr::new(192, 168, 43, 7));
    const HERE: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

    fn access() -> Arc<Access> {
        Access::new(Some("ABCD2345".into()), "0.0.0.0:8080".parse().unwrap())
    }

    fn headers(host: &str, code: Option<&str>) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::HOST, host.parse().unwrap());
        if let Some(code) = code {
            h.insert(header::AUTHORIZATION, format!("Bearer {code}").parse().unwrap());
        }
        h
    }

    #[test]
    fn other_devices_need_the_code() {
        let (a, now) = (access(), Instant::now());
        let host = "192.168.43.10:8080";
        assert_eq!(a.check(PHONE, &headers(host, None), now), Err(Denied::Missing));
        assert_eq!(a.check(PHONE, &headers(host, Some("ABCD2346")), now), Err(Denied::Wrong));
        assert_eq!(a.check(PHONE, &headers(host, Some("")), now), Err(Denied::Wrong));
        assert_eq!(a.check(PHONE, &headers(host, Some("abcd-2345")), now), Ok(Origin::Remote));
        // Підроблений Host не робить запит локальним.
        assert_eq!(a.check(PHONE, &headers("localhost:8080", None), now), Err(Denied::Missing));
    }

    #[test]
    fn local_programs_need_no_code_but_foreign_sites_do() {
        let (a, now) = (access(), Instant::now());
        let mut h = headers("127.0.0.1:8080", None);
        assert_eq!(a.check(HERE, &h, now), Ok(Origin::Local));
        assert_eq!(a.check("::ffff:127.0.0.1".parse().unwrap(), &h, now), Ok(Origin::Local));
        h.insert(header::ORIGIN, "https://example.org".parse().unwrap());
        assert_eq!(a.check(HERE, &h, now), Err(Denied::Missing));
        assert_eq!(a.check(HERE, &headers("example.org:8080", None), now), Err(Denied::Missing));
    }

    #[test]
    fn guessing_is_blocked_per_device() {
        let (a, now) = (access(), Instant::now());
        let (wrong, right) = (headers("k", Some("WRONG")), headers("k", Some("ABCD2345")));
        for _ in 0..MAX_FAILURES {
            assert_eq!(a.check(PHONE, &wrong, now), Err(Denied::Wrong));
        }
        assert_eq!(a.check(PHONE, &right, now), Err(Denied::Blocked(WINDOW)));
        assert_eq!(a.check("192.168.43.8".parse().unwrap(), &right, now), Ok(Origin::Remote));
        assert_eq!(a.check(PHONE, &right, now + WINDOW), Ok(Origin::Remote));
    }

    #[test]
    fn code_survives_restart_until_renewed() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("data/access-code");
        let code = load_code(None, &file, false).unwrap();
        assert_eq!(code.len(), CODE_LEN);
        assert_eq!(load_code(None, &file, false).unwrap(), code);
        assert_ne!(load_code(None, &file, true).unwrap(), code);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert_eq!(load_code(Some("my-secret-1"), &file, false).unwrap(), "MYSECRET1");
        assert!(load_code(Some("1234"), &file, false).is_err());
        std::fs::write(&file, "\n").unwrap();
        assert!(load_code(None, &file, false).is_err());
    }
}
