//! Доступ до сервера з інших пристроїв: локальної мережі та інтернету.
//!
//! Агент змінює файли й запускає команди, тому з інших пристроїв усі `/api/*` (крім `/api/hello`)
//! потребують `Authorization: Bearer <…>`. Програмам на цьому ж комп'ютері код не потрібен.
//!
//! Пристрій один раз називає код доступу в `POST /api/devices` і отримує власний довгий ключ (див. devices.rs).
//! З інтернету приймаються лише такі ключі, а в локальній мережі діє й сам код.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path as FilePath;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use axum::extract::{ConnectInfo, Path, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use rand::Rng;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::devices::{Devices, KEY_LEN};
use crate::remote::Remote;

/// Без схожих між собою символів (0/O, 1/I/L): код вводять з екрана вручну.
const ALPHABET: &[u8] = b"23456789ABCDEFGHJKMNPQRSTUVWXYZ";
const CODE_LEN: usize = 8;
const MAX_FAILURES: u32 = 10;
/// Скільки неправильних кодів за хвилину приймає реєстрація з усього інтернету разом: перебір
/// з багатьох адрес не має шансів, а вже зареєстрованих пристроїв це обмеження не стосується.
const MAX_PUBLIC_FAILURES: u32 = 60;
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

/// Позначка запитів, які прийшли через HTTPS-порт для інтернету.
#[derive(Clone, Copy, Debug)]
pub struct Public;

/// Від кого прийшов запит. Обробники отримують це через `Extension<Device>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    /// Немає в програм на комп'ютері із сервером і в тих, хто в локальній мережі назвав сам код.
    id: Option<String>,
    admin: bool,
}

impl Device {
    /// Чи можна керувати сервером: так для програм на його комп'ютері та пристроїв, позначених адміністраторами.
    /// Сам код доступу такого права не дає.
    pub fn is_admin(&self) -> bool {
        self.admin
    }
}

type Failures = (u32, Instant);

/// Код доступу, пристрої й лічильник невдалих спроб. Без коду сервер слухає лише цей комп'ютер.
pub struct Access {
    code: Option<String>,
    addr: SocketAddr,
    devices: Devices,
    remote: Option<Arc<Remote>>,
    failures: Mutex<HashMap<IpAddr, Failures>>,
    public_failures: Mutex<Option<Failures>>,
}

/// Хто надіслав запит, ще до перевірки коду.
#[derive(Clone, Copy)]
struct Caller {
    public: bool,
    ip: IpAddr,
}

impl Caller {
    fn new(public: bool, peer: IpAddr, headers: &HeaderMap) -> Self {
        let peer = peer.to_canonical();
        // Запит передав проксі або тунель на цьому комп'ютері: без цієї перевірки він виглядав би локальним.
        let forwarded = ["x-forwarded-for", "forwarded", "x-real-ip", "cf-connecting-ip"].iter().any(|h| headers.contains_key(*h));
        let mut ip = peer;
        if forwarded && !public && peer.is_loopback() {
            // Останню адресу дописує сам проксі, а попередні міг вигадати клієнт.
            let last = headers.get_all("x-forwarded-for").iter().next_back().and_then(|v| v.to_str().ok()).and_then(|v| v.rsplit(',').next());
            ip = last.and_then(|v| v.trim().parse::<IpAddr>().ok()).map_or(peer, |ip| ip.to_canonical());
        }
        if let IpAddr::V6(v6) = ip {
            // Один абонент IPv6 має цілу /64.
            ip = std::net::Ipv6Addr::from(u128::from(v6) >> 64 << 64).into();
        }
        Self { public: public || forwarded, ip }
    }

    fn is_local(&self, peer: IpAddr, headers: &HeaderMap) -> bool {
        // Host і Origin теж мають бути локальними, щоб чужий сайт у браузері на цьому комп'ютері
        // не отримав доступу без коду.
        !self.public && peer.to_canonical().is_loopback() && crate::github::check_local_request(headers).is_ok()
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Denied {
    Missing,
    Wrong,
    /// З інтернету назвали код замість ключа пристрою.
    Unregistered,
    /// Тунель або проксі веде на сервер, запущений лише для цього комп'ютера.
    Closed,
    Blocked(Duration),
}

impl Access {
    pub fn new(code: Option<String>, addr: SocketAddr, devices: Devices, remote: Option<Arc<Remote>>) -> Arc<Self> {
        Arc::new(Self { code, addr, devices, remote, failures: Mutex::default(), public_failures: Mutex::default() })
    }

    fn check(&self, public: bool, peer: IpAddr, headers: &HeaderMap, now: Instant) -> Result<(Origin, Device), Denied> {
        let local = (Origin::Local, Device { id: None, admin: true });
        let caller = Caller::new(public, peer, headers);
        if self.code.is_none() {
            return if caller.public { Err(Denied::Closed) } else { Ok(local) };
        }
        if caller.is_local(peer, headers) {
            return Ok(local);
        }
        let given = bearer(headers).ok_or(Denied::Missing)?;
        // Чи правильний код, тут не кажемо: підбирати його можна лише через реєстрацію з її обмеженнями.
        if caller.public && given.len() < KEY_LEN {
            return Err(Denied::Unregistered);
        }
        self.attempt(caller, now, || match self.devices.find(&given) {
            Some((id, admin)) => Some((Origin::Remote, Device { id: Some(id), admin })),
            None => (!caller.public && self.is_code(&given)).then_some((Origin::Remote, Device { id: None, admin: false })),
        })
    }

    fn is_code(&self, given: &str) -> bool {
        self.code.as_deref().is_some_and(|code| same(given, code))
    }

    /// Рахує невдалі спроби з однієї адреси.
    fn attempt<T>(&self, caller: Caller, now: Instant, verify: impl FnOnce() -> Option<T>) -> Result<T, Denied> {
        let mut failures = self.failures.lock().unwrap_or_else(|e| e.into_inner());
        failures.retain(|_, (_, since)| now.duration_since(*since) < WINDOW);
        if let Some((count, since)) = failures.get(&caller.ip) {
            if *count >= MAX_FAILURES {
                return Err(Denied::Blocked(WINDOW - now.duration_since(*since)));
            }
        }
        if let Some(ok) = verify() {
            failures.remove(&caller.ip);
            return Ok(ok);
        }
        failures.entry(caller.ip).or_insert((0, now)).0 += 1;
        Err(Denied::Wrong)
    }

    /// Перевіряє код перед реєстрацією пристрою.
    fn check_code(&self, public: bool, peer: IpAddr, headers: &HeaderMap, now: Instant) -> Result<(), Denied> {
        if self.code.is_none() {
            return Err(Denied::Closed);
        }
        let caller = Caller::new(public, peer, headers);
        let given = bearer(headers).ok_or(Denied::Missing)?;
        let mut total = self.public_failures.lock().unwrap_or_else(|e| e.into_inner());
        if caller.public {
            *total = total.filter(|(_, since)| now.duration_since(*since) < WINDOW);
            if let Some((_, since)) = total.filter(|(count, _)| *count >= MAX_PUBLIC_FAILURES) {
                return Err(Denied::Blocked(WINDOW - now.duration_since(since)));
            }
        }
        let result = self.attempt(caller, now, || self.is_code(&given).then_some(()));
        if caller.public && result == Err(Denied::Wrong) {
            total.get_or_insert((0, now)).0 += 1;
        }
        result
    }

    fn remote_url(&self) -> Option<String> {
        self.remote.as_ref().filter(|r| r.problem().is_none()).map(|r| r.url())
    }

    /// Посилання для інших пристроїв, найімовірніше — першим. Щоразу перелічує мережі заново:
    /// комп'ютер міг під'єднатися до точки доступу вже після запуску сервера.
    fn urls(&self) -> Vec<String> {
        if self.addr.ip().is_loopback() {
            return Vec::new();
        }
        lan_ips(self.addr.ip()).into_iter().map(|ip| format!("http://{}", SocketAddr::new(ip, self.addr.port()))).collect()
    }

    /// Адреси, код і QR для термінала.
    pub fn banner(&self) -> Option<String> {
        if self.addr.ip().is_loopback() {
            return None;
        }
        let code = pretty(self.code.as_ref()?);
        let urls = self.urls();
        let mut out = format!("\nKerno доступний у локальній мережі.\nКод доступу: {code}\n");
        match urls.first() {
            Some(first) => {
                out += "Адреса для телефона чи іншого комп'ютера:\n";
                for url in &urls {
                    out += &format!("  {url}\n");
                }
                out += &terminal_qr(first, &code);
            }
            None => out += "Мережу ще не знайдено. Під'єднайте комп'ютер до Wi-Fi, адреса з'явиться у вебчаті за кнопкою «Телефон».\n",
        }
        out += KEEP_SECRET;
        Some(out)
    }

    /// Те саме для інтернету: показується, коли сертифікат уже є.
    pub fn remote_banner(&self) -> Option<String> {
        let (url, code) = (self.remote_url()?, pretty(self.code.as_ref()?));
        let qr = terminal_qr(&url, &code);
        Some(format!("\nKerno доступний з інтернету: {url}\nКод доступу для нового пристрою: {code}\n{qr}{KEEP_SECRET}"))
    }
}

const KEEP_SECRET: &str = "Не передавайте код стороннім: з ним можна керувати агентом на цьому комп'ютері.\n";

fn terminal_qr(url: &str, code: &str) -> String {
    use qrcode::render::unicode::Dense1x2;
    let Ok(qr) = qrcode::QrCode::new(link(url, code)) else { return String::new() };
    let image = qr.render::<Dense1x2>().dark_color(Dense1x2::Light).light_color(Dense1x2::Dark).build();
    format!("\nАбо наведіть камеру телефона на QR-код:\n\n{image}\n")
}

fn bearer(headers: &HeaderMap) -> Option<String> {
    let value = headers.get(header::AUTHORIZATION)?;
    let token = value.to_str().ok().and_then(|v| v.split_once(' ')).filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"));
    Some(token.map(|(_, token)| normalize(token)).unwrap_or_default())
}

impl IntoResponse for Denied {
    fn into_response(self) -> Response {
        let (status, error) = match self {
            Self::Missing => (StatusCode::UNAUTHORIZED, "Потрібен код доступу. Його показує сервер Kerno під час запуску.".to_string()),
            Self::Wrong => (StatusCode::UNAUTHORIZED, "Неправильний код доступу, або цей пристрій відключено.".to_string()),
            Self::Unregistered => (StatusCode::UNAUTHORIZED, "Щоб увійти через інтернет, оновіть додаток Kerno і введіть код доступу ще раз.".to_string()),
            Self::Closed => (StatusCode::FORBIDDEN, "Сервер запущено лише для цього комп'ютера. Щоб відкрити його для інших, запустіть Kerno з --lan або --domain.".to_string()),
            Self::Blocked(left) => (StatusCode::TOO_MANY_REQUESTS, format!("Забагато неправильних кодів. Спробуйте через {} с.", left.as_secs() + 1)),
        };
        let mut response = (status, Json(json!({ "error": error }))).into_response();
        if let Self::Blocked(left) = self {
            response.headers_mut().insert(header::RETRY_AFTER, (left.as_secs() + 1).into());
        } else if status == StatusCode::UNAUTHORIZED {
            response.headers_mut().insert(header::WWW_AUTHENTICATE, header::HeaderValue::from_static("Bearer"));
        }
        response
    }
}

/// Перевіряє код або ключ і передає обробнику `Origin` та `Device`.
pub async fn guard(
    State(access): State<Arc<Access>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    public: Option<Extension<Public>>,
    mut request: Request,
    next: Next,
) -> Response {
    match access.check(public.is_some(), peer.ip(), request.headers(), Instant::now()) {
        Ok((origin, device)) => {
            request.extensions_mut().insert(origin);
            request.extensions_mut().insert(device);
            next.run(request).await
        }
        Err(denied) => denied.into_response(),
    }
}

/// `GET /api/hello`: за цією відповіддю клієнт впізнає сервер у мережі. Код не потрібен.
pub async fn hello(
    State(access): State<Arc<Access>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    public: Option<Extension<Public>>,
    headers: HeaderMap,
) -> Json<Value> {
    let caller = Caller::new(public.is_some(), peer.ip(), &headers);
    let local = if access.code.is_none() { !caller.public } else { caller.is_local(peer.ip(), &headers) };
    Json(json!({
        "app": "kerno",
        "name": gethostname::gethostname().to_string_lossy(),
        "version": env!("CARGO_PKG_VERSION"),
        "auth": !local,
    }))
}

#[derive(Deserialize)]
pub struct NewDevice {
    #[serde(default)]
    name: String,
}

/// `POST /api/devices` з кодом доступу: реєструє пристрій і видає йому ключ. Код після цього не потрібен.
pub async fn register(
    State(access): State<Arc<Access>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    public: Option<Extension<Public>>,
    headers: HeaderMap,
    Json(new): Json<NewDevice>,
) -> Response {
    if let Err(denied) = access.check_code(public.is_some(), peer.ip(), &headers, Instant::now()) {
        return denied.into_response();
    }
    match access.devices.add(&new.name) {
        Ok(key) => ([(header::CACHE_CONTROL, "no-store")], Json(json!({ "token": key }))).into_response(),
        Err(e) => failed(e),
    }
}

/// `GET /api/devices`: зареєстровані пристрої та адреса сервера в інтернеті.
pub async fn devices(State(access): State<Arc<Access>>, Extension(device): Extension<Device>) -> Json<Value> {
    Json(json!({ "devices": access.devices.list(), "current": device.id, "admin": device.admin, "remote_url": access.remote_url() }))
}

fn admins_only() -> Response {
    let error = "Це може зробити лише адміністратор: з комп'ютера із сервером або з пристрою, який там позначено адміністратором.";
    (StatusCode::FORBIDDEN, Json(json!({ "error": error }))).into_response()
}

#[derive(Deserialize)]
pub struct Rights {
    admin: bool,
}

/// `PATCH /api/devices/{id}`: надає або знімає права адміністратора.
pub async fn change_device(
    State(access): State<Arc<Access>>,
    Extension(device): Extension<Device>,
    Path(id): Path<String>,
    Json(rights): Json<Rights>,
) -> Response {
    if !device.is_admin() {
        return admins_only();
    }
    match access.devices.set_admin(&id, rights.admin) {
        Ok(true) => Json(json!({ "admin": rights.admin })).into_response(),
        Ok(false) => (StatusCode::NOT_FOUND, Json(json!({ "error": "Такого пристрою вже немає." }))).into_response(),
        Err(e) => failed(e),
    }
}

/// `DELETE /api/devices/{id}`: ключ пристрою більше не діє. Себе може відключити кожен, інших — адміністратор.
pub async fn remove_device(State(access): State<Arc<Access>>, Extension(device): Extension<Device>, Path(id): Path<String>) -> Response {
    if !device.is_admin() && device.id.as_deref() != Some(id.as_str()) {
        return admins_only();
    }
    match access.devices.remove(&id) {
        Ok(removed) => Json(json!({ "removed": removed })).into_response(),
        Err(e) => failed(e),
    }
}

fn failed(error: anyhow::Error) -> Response {
    (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": format!("{error:#}") }))).into_response()
}

/// `GET /api/pairing`: код, адреси й QR для вебчату на комп'ютері із сервером.
pub async fn pairing(State(access): State<Arc<Access>>, Extension(origin): Extension<Origin>) -> Response {
    if !origin.is_local() {
        let error = json!({ "error": "Код видно лише на комп'ютері із сервером." });
        return (StatusCode::FORBIDDEN, Json(error)).into_response();
    }
    let Some(code) = access.code.as_deref().map(pretty) else {
        return Json(json!({ "open": false })).into_response();
    };
    let remote = access.remote.as_ref().map(|r| json!({ "url": r.url(), "problem": r.problem() }));
    let urls = access.urls();
    // Адреса в інтернеті працює звідусіль, тож QR веде на неї, щойно вона готова.
    let target = access.remote_url().or_else(|| urls.first().cloned());
    let qr = target.and_then(|url| qrcode::QrCode::new(link(&url, &code)).ok()).map(|qr| {
        qr.render::<qrcode::render::svg::Color>().min_dimensions(220, 220).build()
    });
    ([(header::CACHE_CONTROL, "no-store")], Json(json!({ "open": true, "code": code, "urls": urls, "remote": remote, "qr_svg": qr }))).into_response()
}

fn link(url: &str, code: &str) -> String {
    format!("{url}/?token={code}")
}

/// Регістр, дефіси й пробіли не мають значення.
pub fn normalize(code: &str) -> String {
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
pub fn load_code(explicit: Option<&str>, file: &FilePath, renew: bool) -> Result<String> {
    let valid = |code: &str| (CODE_LEN..KEY_LEN).contains(&code.len());
    if let Some(raw) = explicit {
        let code = normalize(raw);
        anyhow::ensure!(valid(&code), "код доступу має містити від {CODE_LEN} до {} латинських літер або цифр", KEY_LEN - 1);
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
    let code = random(CODE_LEN);
    save(file, &pretty(&code)).with_context(|| format!("не вдалося зберегти код доступу в {}", file.display()))?;
    Ok(code)
}

pub fn random(len: usize) -> String {
    let mut rng = rand::rng();
    (0..len).map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char).collect()
}

/// Новий файл замість старого, на Unix доступний лише власнику.
pub fn save(file: &FilePath, code: &str) -> Result<()> {
    use std::io::Write;
    let dir = file.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(FilePath::new("."));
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
        Access::new(Some("ABCD2345".into()), "0.0.0.0:8080".parse().unwrap(), Devices::default(), None)
    }

    fn seen(result: Result<(Origin, Device), Denied>) -> Result<Origin, Denied> {
        result.map(|(origin, _)| origin)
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
        assert_eq!(seen(a.check(false, PHONE, &headers(host, None), now)), Err(Denied::Missing));
        assert_eq!(seen(a.check(false, PHONE, &headers(host, Some("ABCD2346")), now)), Err(Denied::Wrong));
        assert_eq!(seen(a.check(false, PHONE, &headers(host, Some("")), now)), Err(Denied::Wrong));
        assert_eq!(seen(a.check(false, PHONE, &headers(host, Some("abcd-2345")), now)), Ok(Origin::Remote));
        // Підроблений Host не робить запит локальним.
        assert_eq!(seen(a.check(false, PHONE, &headers("localhost:8080", None), now)), Err(Denied::Missing));
    }

    #[test]
    fn local_programs_need_no_code_but_foreign_sites_do() {
        let (a, now) = (access(), Instant::now());
        let mut h = headers("127.0.0.1:8080", None);
        assert_eq!(seen(a.check(false, HERE, &h, now)), Ok(Origin::Local));
        assert_eq!(seen(a.check(false, "::ffff:127.0.0.1".parse().unwrap(), &h, now)), Ok(Origin::Local));
        h.insert(header::ORIGIN, "https://example.org".parse().unwrap());
        assert_eq!(seen(a.check(false, HERE, &h, now)), Err(Denied::Missing));
        assert_eq!(seen(a.check(false, HERE, &headers("example.org:8080", None), now)), Err(Denied::Missing));
    }

    #[test]
    fn guessing_is_blocked_per_device() {
        let (a, now) = (access(), Instant::now());
        let (wrong, right) = (headers("k", Some("WRONG")), headers("k", Some("ABCD2345")));
        for _ in 0..MAX_FAILURES {
            assert_eq!(seen(a.check(false, PHONE, &wrong, now)), Err(Denied::Wrong));
        }
        assert_eq!(seen(a.check(false, PHONE, &right, now)), Err(Denied::Blocked(WINDOW)));
        assert_eq!(seen(a.check(false, "192.168.43.8".parse().unwrap(), &right, now)), Ok(Origin::Remote));
        assert_eq!(seen(a.check(false, PHONE, &right, now + WINDOW)), Ok(Origin::Remote));
    }

    #[test]
    fn internet_needs_a_registered_device() {
        let (a, now) = (access(), Instant::now());
        let stranger: IpAddr = "203.0.113.5".parse().unwrap();
        let host = "kerno.example.com";
        assert_eq!(a.check(true, stranger, &headers(host, None), now), Err(Denied::Missing));
        // Код лише реєструє, і відповідь не каже, чи він правильний.
        assert_eq!(a.check(true, stranger, &headers(host, Some("ABCD2345")), now), Err(Denied::Unregistered));
        assert_eq!(a.check(true, stranger, &headers(host, Some("ABCD2346")), now), Err(Denied::Unregistered));
        // Навіть із цього комп'ютера HTTPS-порт не робить запит локальним.
        assert_eq!(a.check(true, HERE, &headers("127.0.0.1", None), now), Err(Denied::Missing));

        assert_eq!(a.check_code(true, stranger, &headers(host, Some("abcd-2345")), now), Ok(()));
        let key = a.devices.add("Телефон").unwrap();
        let (origin, device) = a.check(true, stranger, &headers(host, Some(&key)), now).unwrap();
        assert!(origin == Origin::Remote && !device.is_admin());
        let id = device.id.unwrap();
        a.devices.set_admin(&id, true).unwrap();
        assert!(a.check(true, stranger, &headers(host, Some(&key)), now).unwrap().1.is_admin());
        // Спільний код адміністратором не робить, а комп'ютер із сервером ним є завжди.
        assert!(!a.check(false, PHONE, &headers("k", Some("ABCD2345")), now).unwrap().1.is_admin());
        assert!(a.check(false, HERE, &headers("localhost", None), now).unwrap().1.is_admin());
        assert_eq!(seen(a.check(false, PHONE, &headers("k", Some(&key)), now)), Ok(Origin::Remote));
        assert!(a.devices.remove(&id).unwrap());
        assert_eq!(a.check(true, stranger, &headers(host, Some(&key)), now), Err(Denied::Wrong));
    }

    #[test]
    fn code_guessing_from_many_addresses_is_capped() {
        let (a, now) = (access(), Instant::now());
        let ip = |n: u32| IpAddr::V4(Ipv4Addr::from(0xCB00_7100 + n));
        for n in 0..MAX_PUBLIC_FAILURES {
            assert_eq!(a.check_code(true, ip(n), &headers("k", Some("WRONG234")), now), Err(Denied::Wrong));
        }
        let right = headers("k", Some("ABCD2345"));
        assert_eq!(a.check_code(true, ip(200), &right, now), Err(Denied::Blocked(WINDOW)));
        // Локальна мережа від цього не страждає.
        assert_eq!(a.check_code(false, PHONE, &right, now), Ok(()));
        assert_eq!(a.check_code(true, ip(200), &right, now + WINDOW), Ok(()));
    }

    #[test]
    fn proxied_requests_are_never_local() {
        let now = Instant::now();
        let mut h = headers("127.0.0.1:8080", None);
        h.insert("x-forwarded-for", "127.0.0.1, 203.0.113.5".parse().unwrap());
        assert_eq!(access().check(false, HERE, &h, now), Err(Denied::Missing));
        assert_eq!(Caller::new(false, HERE, &h).ip, "203.0.113.5".parse::<IpAddr>().unwrap());
        // Пристрій у мережі не може назватися іншою адресою, щоб обійти блокування.
        assert_eq!(Caller::new(false, PHONE, &h).ip, PHONE);
        let closed = Access::new(None, "127.0.0.1:8080".parse().unwrap(), Devices::default(), None);
        assert_eq!(closed.check(false, HERE, &h, now), Err(Denied::Closed));
        assert_eq!(seen(closed.check(false, HERE, &headers("localhost", None), now)), Ok(Origin::Local));
        let v6 = |s: &str| Caller::new(true, s.parse().unwrap(), &HeaderMap::new()).ip;
        assert_eq!(v6("2001:db8::1"), v6("2001:db8::ffff:1"));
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
