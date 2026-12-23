//! Доступ до сервера з інтернету (`--domain`). Без домену цей режим вимкнено.
//!
//! Другий порт приймає лише HTTPS. Сертифікат Let's Encrypt сервер отримує й поновлює сам (перевірка
//! TLS-ALPN-01 іде через той самий порт), тож окремий вебсервер не потрібен. Зовні має бути видно порт 443:
//! якщо сервер стоїть за роутером, той передає його на цей комп'ютер. Усі запити звідси вважаються чужими, доки пристрій не назве свій ключ.

use std::net::{IpAddr, Ipv6Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use anyhow::{ensure, Context, Result};
use axum::Router;
use futures_util::StreamExt;
use tokio_rustls_acme::caches::DirCache;
use tokio_rustls_acme::{AcmeConfig, EventOk};

const DDNS_PERIOD: Duration = Duration::from_secs(300);

pub struct Options {
    /// Порт цього комп'ютера, на який приходить зовнішній 443.
    pub port: u16,
    /// Тека для сертифіката й ключа облікового запису ACME.
    pub dir: PathBuf,
    pub ddns_url: Option<String>,
    /// Інша служба ACME замість Let's Encrypt і її кореневий сертифікат.
    pub directory: Option<String>,
    pub ca: Option<PathBuf>,
}

pub struct Remote {
    domain: String,
    /// Чому сервер ще не доступний з інтернету; `None` — сертифікат є.
    problem: RwLock<Option<String>>,
}

impl Remote {
    pub fn new(domain: &str) -> Result<Arc<Self>> {
        let problem = RwLock::new(Some("Отримую сертифікат…".to_string()));
        Ok(Arc::new(Self { domain: parse_domain(domain)?, problem }))
    }

    pub fn url(&self) -> String {
        format!("https://{}", self.domain)
    }

    pub fn problem(&self) -> Option<String> {
        self.problem.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn set_problem(&self, problem: Option<String>) {
        *self.problem.write().unwrap_or_else(|e| e.into_inner()) = problem;
    }

    /// Відкриває HTTPS-порт і у фоні отримує сертифікат. `ready` викликається один раз, коли сертифікат є.
    pub fn serve(self: Arc<Self>, options: Options, app: Router, ready: impl Fn() + Send + 'static) -> Result<axum_server::Handle<SocketAddr>> {
        let mut config = AcmeConfig::new([&self.domain]).cache(DirCache::new(options.dir)).directory_lets_encrypt(true);
        if let Some(url) = &options.directory {
            config = config.directory(url);
        }
        if let Some(ca) = &options.ca {
            config = config.client_tls_config(client_trusting(ca)?);
        }
        let mut state = config.state();
        let mut tls = rustls::ServerConfig::builder_with_provider(state.crypto_provider())
            .with_safe_default_protocol_versions()?
            .with_no_client_auth()
            .with_cert_resolver(state.resolver());
        tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        let acceptor = state.axum_acceptor(Arc::new(tls));

        let listener = listen(options.port).with_context(|| format!("не вдалося відкрити порт HTTPS {}", options.port))?;
        let port = listener.local_addr()?.port();
        tracing::info!("HTTPS для {} слухає порт {port}; ззовні він має бути доступний як порт 443", self.domain);
        let handle = axum_server::Handle::new();
        let server = axum_server::from_tcp(listener)?.acceptor(acceptor).handle(handle.clone()).first_request_timeout(Duration::from_secs(30));
        tokio::spawn(async move {
            if let Err(e) = server.serve(app.into_make_service_with_connect_info::<SocketAddr>()).await {
                tracing::error!("HTTPS: {e}");
            }
        });
        if let Some(url) = options.ddns_url.filter(|u| !u.trim().is_empty()) {
            tokio::spawn(update_dns(url));
        }
        tokio::spawn(async move {
            while let Some(event) = state.next().await {
                match event {
                    Ok(EventOk::DeployedCachedCert | EventOk::DeployedNewCert) => {
                        if self.problem().is_some() {
                            self.set_problem(None);
                            ready();
                        }
                    }
                    Ok(_) => {}
                    // Старий сертифікат ще діє, а поновлення повторюється саме.
                    Err(e) if self.problem().is_none() => tracing::warn!("сертифікат HTTPS: {e}"),
                    Err(e) => {
                        let hint = self.hint(port).await;
                        tracing::error!("сертифікат для {} ще не видано, спробую знову. {hint} Подробиці: {e}", self.domain);
                        self.set_problem(Some(hint));
                    }
                }
            }
        });
        Ok(handle)
    }

    /// Що перевірити, коли служба сертифікатів не достукалася до сервера.
    async fn hint(&self, port: u16) -> String {
        let ips: Vec<IpAddr> = tokio::net::lookup_host((self.domain.as_str(), 443)).await.map(|a| a.map(|a| a.ip()).collect()).unwrap_or_default();
        if ips.is_empty() {
            return format!("Домен {} ще не вказує на жодну адресу.", self.domain);
        }
        let list = ips.iter().map(IpAddr::to_string).collect::<Vec<_>>().join(", ");
        if ips.iter().all(|ip| is_private(*ip)) {
            return format!("Домен вказує на {list}, а ця адреса недоступна з інтернету. Потрібна публічна («біла») IP-адреса від провайдера.");
        }
        format!("Домен вказує на {list}. Перевірте, що це публічна адреса сервера і що порт 443 ззовні веде на порт {port} цього комп'ютера (роутер, брандмауер).")
    }
}

/// IPv6 разом з IPv4, а якщо IPv6 вимкнено — лише IPv4.
fn listen(port: u16) -> std::io::Result<std::net::TcpListener> {
    let listener = std::net::TcpListener::bind((Ipv6Addr::UNSPECIFIED, port)).or_else(|_| std::net::TcpListener::bind(("0.0.0.0", port)))?;
    listener.set_nonblocking(true)?;
    Ok(listener)
}

/// Адреси, до яких не можна дістатися з інтернету, зокрема за NAT провайдера (100.64.0.0/10).
fn is_private(ip: IpAddr) -> bool {
    match ip.to_canonical() {
        IpAddr::V4(ip) => {
            let [a, b, ..] = ip.octets();
            ip.is_private() || ip.is_loopback() || ip.is_link_local() || ip.is_unspecified() || (a == 100 && (64..128).contains(&b))
        }
        IpAddr::V6(ip) => ip.is_loopback() || ip.is_unique_local() || ip.is_unicast_link_local() || ip.is_unspecified(),
    }
}

/// Приймає й адресу, скопійовану з браузера.
fn parse_domain(raw: &str) -> Result<String> {
    let raw = raw.trim();
    let name = raw.strip_prefix("https://").unwrap_or(raw).trim_end_matches('/').to_ascii_lowercase();
    let valid = name.contains('.')
        && name.parse::<IpAddr>().is_err()
        && name.split('.').all(|part| !part.is_empty() && !part.starts_with('-') && !part.ends_with('-') && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'));
    ensure!(valid, "«{raw}» не схоже на домен. Потрібне ім'я на зразок kerno.example.com, без порту; IP-адреса не підходить");
    Ok(name)
}

fn client_trusting(ca: &std::path::Path) -> Result<Arc<rustls::ClientConfig>> {
    use rustls::pki_types::{pem::PemObject, CertificateDer};
    let mut roots = rustls::RootCertStore::empty();
    for cert in CertificateDer::pem_file_iter(ca).with_context(|| format!("не вдалося прочитати {}", ca.display()))? {
        roots.add(cert?)?;
    }
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    Ok(Arc::new(rustls::ClientConfig::builder_with_provider(provider).with_safe_default_protocol_versions()?.with_root_certificates(roots).with_no_client_auth()))
}

/// Адреса сервера може змінюватися, тож служба динамічного DNS має регулярно дізнаватися нову.
async fn update_dns(url: String) {
    let client = reqwest::Client::builder().timeout(Duration::from_secs(30)).build().unwrap_or_default();
    let mut last = None;
    loop {
        // У посиланні є секретний ключ, тому в журнал воно не потрапляє.
        let result = match client.get(&url).send().await.and_then(reqwest::Response::error_for_status) {
            // DuckDNS повідомляє про помилку словом KO зі звичайним статусом 200.
            Ok(r) => match r.text().await {
                Ok(text) if text.trim_start().starts_with("KO") => Err("служба відхилила запит, перевірте ddns_url".to_string()),
                _ => Ok(()),
            },
            Err(e) => Err(e.without_url().to_string()),
        };
        if last.as_ref() != Some(&result) {
            match &result {
                Ok(()) => tracing::info!("динамічний DNS оновлено"),
                Err(e) => tracing::warn!("динамічний DNS не оновлено: {e}"),
            }
        }
        last = Some(result);
        tokio::time::sleep(DDNS_PERIOD).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn domains() {
        assert_eq!(parse_domain(" https://Kerno.Example.com/ ").unwrap(), "kerno.example.com");
        for bad in ["", "kerno", "203.0.113.5", "kerno.example.com:443", "http://kerno.example.com", "a..b", "кер.укр", "kerno.example.com/chat"] {
            assert!(parse_domain(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn addresses_behind_provider_nat_are_private() {
        for ip in ["192.168.1.2", "100.64.3.4", "10.0.0.1", "127.0.0.1", "::1", "fd00::1", "::ffff:10.0.0.1"] {
            assert!(is_private(ip.parse().unwrap()), "{ip}");
        }
        assert!(!is_private("203.0.113.5".parse().unwrap()) && !is_private("100.128.0.1".parse().unwrap()));
    }
}
