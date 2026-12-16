use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RadianError {
    InvalidConfig(String),
    InvalidShape(String),
    UnsupportedArch(String),
    BackendUnavailable(String),
    Io(String),
    Unimplemented(&'static str),
}

impl fmt::Display for RadianError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::InvalidShape(msg) => write!(f, "invalid shape: {msg}"),
            Self::UnsupportedArch(msg) => write!(f, "unsupported architecture: {msg}"),
            Self::BackendUnavailable(msg) => write!(f, "backend unavailable: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::Unimplemented(feature) => write!(f, "not yet implemented: {feature}"),
        }
    }
}

impl std::error::Error for RadianError {}

impl From<std::io::Error> for RadianError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

pub type Result<T> = std::result::Result<T, RadianError>;
