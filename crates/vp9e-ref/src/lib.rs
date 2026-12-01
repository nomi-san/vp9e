//! CPU reference implementations of every bit-exact stage of the encoder: transforms,
//! quantization, prediction, the loop filter, contexts and tokens.
//!
//! Each GPU kernel that must match the decoder is property-tested against its reference here,
//! on random inputs, on every GPU runtime. The references favour obvious correctness over
//! speed and follow the specification's integer arithmetic step by step.
