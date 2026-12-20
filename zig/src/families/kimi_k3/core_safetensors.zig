//! Kimi's safetensors and SiOQ names taken from core's own readers, so a program that links core owns them once.
const core = @import("core");
const st = core.safetensors;
pub const DType = st.DType;
pub const headerSize = st.headerSize;
pub const index = st.index;
pub const parseHeaderPrefix = st.parseHeaderPrefix;
pub const sioq_loader = core.sioq_loader;
