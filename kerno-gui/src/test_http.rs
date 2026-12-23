//! Найпростіший HTTP-сервер для тестів: читає один запит і відповідає.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

/// Перший рядок запиту і його тіло.
pub fn read_request(stream: &mut TcpStream) -> (String, Vec<u8>) {
    let mut request = BufReader::new(stream);
    let (mut first, mut length) = (String::new(), 0);
    assert_ne!(request.read_line(&mut first).unwrap(), 0);
    loop {
        let mut line = String::new();
        assert_ne!(request.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            length = value.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; length];
    request.read_exact(&mut body).unwrap();
    (first, body)
}

pub fn reply(stream: &mut TcpStream, body: &str) {
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
}
