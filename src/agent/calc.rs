//! Калькулятор для інструмента `calc`: рекурсивний спуск, без eval і без доступу до системи.
//!
//! Підтримує `+ - * / % ^` (степінь праворуч-асоціативний), дужки, унарний мінус,
//! константи `pi`, `e`, функції `sqrt abs ln log log2 log10 exp sin cos tan asin acos atan
//! round floor ceil min max pow`, а також `×`, `÷`, `−` і десяткову кому між цифрами.

use anyhow::{bail, Result};

pub fn eval(expr: &str) -> Result<f64> {
    let norm: String = normalize(expr);
    let mut p = Parser {
        s: norm.as_bytes(),
        i: 0,
        depth: 0,
    };
    let v = p.expr()?;
    p.ws();
    if p.i != p.s.len() {
        bail!("зайвий символ на позиції {}", p.i + 1);
    }
    if !v.is_finite() {
        bail!("результат не є скінченним числом");
    }
    Ok(v)
}

/// Красивий вивід: цілі без «.0», решта до 12 значущих цифр.
pub fn format(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{:.12}", v);
        let s = s.trim_end_matches('0').trim_end_matches('.');
        s.to_string()
    }
}

fn normalize(expr: &str) -> String {
    let chars: Vec<char> = expr.chars().collect();
    let mut out = String::with_capacity(expr.len());
    for (i, &c) in chars.iter().enumerate() {
        let digit = |j: Option<usize>| {
            j.and_then(|j| chars.get(j))
                .is_some_and(|c| c.is_ascii_digit())
        };
        match c {
            '×' | '·' => out.push('*'),
            '÷' => out.push('/'),
            '−' | '–' => out.push('-'),
            // «2,5» — десяткова кома; «max(1, 2)» — розділювач аргументів.
            ',' if digit(i.checked_sub(1)) && digit(Some(i + 1)) && !in_call(&chars[..i]) => {
                out.push('.')
            }
            _ => out.push(c),
        }
    }
    out.replace("**", "^")
}

/// Чи стоїть позиція всередині виклику функції (є незакрита дужка після літер).
fn in_call(before: &[char]) -> bool {
    let mut depth_fn = Vec::new();
    for (i, &c) in before.iter().enumerate() {
        if c == '(' {
            depth_fn.push(i > 0 && before[i - 1].is_ascii_alphabetic());
        } else if c == ')' {
            depth_fn.pop();
        }
    }
    depth_fn.last().copied().unwrap_or(false)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    depth: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }

    fn expr(&mut self) -> Result<f64> {
        self.depth += 1;
        if self.depth > 64 {
            bail!("надто глибока вкладеність");
        }
        let mut v = self.term()?;
        while let Some(c @ (b'+' | b'-')) = self.peek() {
            self.i += 1;
            let r = self.term()?;
            v = if c == b'+' { v + r } else { v - r };
        }
        self.depth -= 1;
        Ok(v)
    }

    fn term(&mut self) -> Result<f64> {
        let mut v = self.unary()?;
        while let Some(c @ (b'*' | b'/' | b'%')) = self.peek() {
            self.i += 1;
            let r = self.unary()?;
            v = match c {
                b'*' => v * r,
                b'/' => {
                    if r == 0.0 {
                        bail!("ділення на нуль");
                    }
                    v / r
                }
                _ => {
                    if r == 0.0 {
                        bail!("остача від ділення на нуль");
                    }
                    v % r
                }
            };
        }
        Ok(v)
    }

    fn unary(&mut self) -> Result<f64> {
        match self.peek() {
            Some(b'-') => {
                self.i += 1;
                Ok(-self.unary()?)
            }
            Some(b'+') => {
                self.i += 1;
                self.unary()
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<f64> {
        let base = self.atom()?;
        if self.peek() == Some(b'^') {
            self.i += 1;
            let exp = self.unary()?;
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn atom(&mut self) -> Result<f64> {
        match self.peek() {
            Some(b'(') => {
                self.i += 1;
                let v = self.expr()?;
                if self.peek() != Some(b')') {
                    bail!("немає закриваючої дужки");
                }
                self.i += 1;
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let st = self.i;
                while self.i < self.s.len()
                    && (self.s[self.i].is_ascii_digit() || self.s[self.i] == b'.')
                {
                    self.i += 1;
                }
                if self.i < self.s.len() && matches!(self.s[self.i], b'e' | b'E') {
                    let save = self.i;
                    self.i += 1;
                    if self.i < self.s.len() && matches!(self.s[self.i], b'+' | b'-') {
                        self.i += 1;
                    }
                    if self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                        while self.i < self.s.len() && self.s[self.i].is_ascii_digit() {
                            self.i += 1;
                        }
                    } else {
                        self.i = save;
                    }
                }
                let t = std::str::from_utf8(&self.s[st..self.i])?;
                t.parse::<f64>()
                    .map_err(|_| anyhow::anyhow!("неправильне число «{t}»"))
            }
            Some(c) if c.is_ascii_alphabetic() => {
                let st = self.i;
                while self.i < self.s.len()
                    && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == b'_')
                {
                    self.i += 1;
                }
                let name = std::str::from_utf8(&self.s[st..self.i])?.to_ascii_lowercase();
                if self.peek() == Some(b'(') {
                    self.i += 1;
                    let mut args = Vec::new();
                    if self.peek() != Some(b')') {
                        loop {
                            args.push(self.expr()?);
                            match self.peek() {
                                Some(b',') => self.i += 1,
                                Some(b')') => break,
                                _ => bail!("очікувалась кома або дужка у {name}()"),
                            }
                        }
                    }
                    self.i += 1;
                    return call(&name, &args);
                }
                match name.as_str() {
                    "pi" => Ok(std::f64::consts::PI),
                    "e" => Ok(std::f64::consts::E),
                    _ => bail!("невідома назва «{name}»"),
                }
            }
            Some(c) => bail!("неочікуваний символ «{}»", c as char),
            None => bail!("вираз обірвався"),
        }
    }
}

fn call(name: &str, a: &[f64]) -> Result<f64> {
    let one = |f: fn(f64) -> f64| -> Result<f64> {
        if a.len() != 1 {
            bail!("{name}() приймає 1 аргумент");
        }
        Ok(f(a[0]))
    };
    match name {
        "sqrt" => {
            if a.first().is_some_and(|x| *x < 0.0) {
                bail!("корінь з від'ємного числа");
            }
            one(f64::sqrt)
        }
        "abs" => one(f64::abs),
        "ln" => one(f64::ln),
        "log" | "log10" if a.len() == 1 => one(f64::log10),
        "log" if a.len() == 2 => Ok(a[0].log(a[1])),
        "log2" => one(f64::log2),
        "exp" => one(f64::exp),
        "sin" => one(f64::sin),
        "cos" => one(f64::cos),
        "tan" => one(f64::tan),
        "asin" => one(f64::asin),
        "acos" => one(f64::acos),
        "atan" => one(f64::atan),
        "floor" => one(f64::floor),
        "ceil" => one(f64::ceil),
        "round" if a.len() == 2 => {
            let m = 10f64.powi(a[1] as i32);
            Ok((a[0] * m).round() / m)
        }
        "round" => one(f64::round),
        "pow" if a.len() == 2 => Ok(a[0].powf(a[1])),
        "min" if !a.is_empty() => Ok(a.iter().copied().fold(f64::INFINITY, f64::min)),
        "max" if !a.is_empty() => Ok(a.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        _ => bail!("невідома функція {name}() або неправильна кількість аргументів"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic() {
        let cases = [
            ("2+2*2", 6.0),
            ("(2+2)*2", 8.0),
            ("2^3^2", 512.0),
            ("-2^2", -4.0),
            ("2350*17/100", 399.5),
            ("10 % 3", 1.0),
            ("sqrt(16) + abs(-3)", 7.0),
            ("max(1, 5, 3) - min(4, 2)", 3.0),
            ("2,5 × 4", 10.0),
            ("12 ÷ 4 − 1", 2.0),
            ("round(2.71828, 2)", 2.72),
            ("1e3 + 1", 1001.0),
            ("2**10", 1024.0),
            ("log(8, 2)", 3.0),
        ];
        for (e, want) in cases {
            let got = eval(e).unwrap_or_else(|err| panic!("{e}: {err}"));
            assert!((got - want).abs() < 1e-9, "{e} = {got}, а треба {want}");
        }
    }

    #[test]
    fn errors() {
        for e in ["1/0", "2+", "foo(1)", "(1+2", "1 2", "sqrt(-1)", "rm -rf"] {
            assert!(eval(e).is_err(), "{e}");
        }
    }

    #[test]
    fn formatting() {
        assert_eq!(format(4.0), "4");
        assert_eq!(format(399.5), "399.5");
        assert_eq!(format(1.0 / 3.0), "0.333333333333");
    }
}
