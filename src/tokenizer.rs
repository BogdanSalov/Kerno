//! Байтовий токенізатор: 256 байтів UTF-8 + службові токени.
//! Працює з будь-якою мовою, зокрема з українською, без навчання словника.

pub const BOS: u32 = 256;
pub const SEP: u32 = 257;
pub const THINK: u32 = 258;
pub const EOS: u32 = 259;
pub const VOCAB: usize = 260;

pub fn encode(text: &str) -> Vec<u32> {
    text.bytes().map(|b| b as u32).collect()
}

/// Декодує, пропускаючи службові токени; некоректний UTF-8 замінюється на �.
pub fn decode(tokens: &[u32]) -> String {
    let bytes: Vec<u8> = tokens.iter().filter(|&&t| t < 256).map(|&t| t as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}
