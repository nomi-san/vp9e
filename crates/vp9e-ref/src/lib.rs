//! CPU reference implementations of every bit-exact stage of the encoder: transforms,
//! quantization, prediction, the loop filter, contexts and tokens.
//!
//! Each GPU kernel that must match the decoder is property-tested against its reference here,
//! on random inputs, on every GPU runtime. The references favour obvious correctness over
//! speed and follow the specification's integer arithmetic step by step. What decoders must
//! reproduce is generic over the samples ([`sample::Sample`]): 8 bits or 10.

#![cfg_attr(test, allow(clippy::cast_possible_truncation))]

pub mod color;
pub mod encoder;
pub mod fdct;
pub mod hdr;
pub mod inter;
pub mod intra;
pub mod loopfilter;
pub mod md5;
pub mod quant;
pub mod sample;
pub mod shape;
pub mod streams;
pub mod transform;
