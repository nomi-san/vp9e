//! Generated bindings: types and constants only, never functions to link. Regenerate them with
//! `scripts/gen-bindings.ps1`; never edit them by hand. Every directory below this module holds
//! generated files only.

#[cfg(windows)]
#[allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code,
    unreachable_pub,
    missing_debug_implementations,
    unnecessary_transmutes,
    clippy::all,
    clippy::pedantic
)]
pub mod windows {
    pub mod cuda;
    pub mod d3d11;
    pub mod d3d11_guids;
    pub mod nvenc;
    pub mod nvenc_guids;
    pub mod nvenc_versions;
}
