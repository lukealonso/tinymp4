//! Minimal hand-written NVIDIA Video Codec SDK 12.0 (`nvEncodeAPI.h`) ABI definitions.
//! Struct sizes, alignments, and field offsets are verified by compile-time assertions
//! against the official NVENC 12.0 C header.

#![allow(non_camel_case_types, non_snake_case, dead_code, clippy::upper_case_acronyms)]

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};

pub const NVENCAPI_MAJOR_VERSION: u32 = 12;
pub const NVENCAPI_MINOR_VERSION: u32 = 0;
pub const NVENCAPI_VERSION: u32 = NVENCAPI_MAJOR_VERSION | (NVENCAPI_MINOR_VERSION << 24);

const fn struct_version(ver: u32) -> u32 {
    NVENCAPI_VERSION | (ver << 16) | (0x7 << 28)
}

pub const NV_ENCODE_API_FUNCTION_LIST_VER: u32 = struct_version(2);
pub const NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER: u32 = struct_version(1);
pub const NV_ENC_CAPS_PARAM_VER: u32 = struct_version(1);
pub const NV_ENC_PRESET_CONFIG_VER: u32 = struct_version(4) | (1 << 31);
pub const NV_ENC_CONFIG_VER: u32 = struct_version(8) | (1 << 31);
pub const NV_ENC_INITIALIZE_PARAMS_VER: u32 = struct_version(5) | (1 << 31);
pub const NV_ENC_REGISTER_RESOURCE_VER: u32 = struct_version(4);
pub const NV_ENC_MAP_INPUT_RESOURCE_VER: u32 = struct_version(4);
pub const NV_ENC_CREATE_BITSTREAM_BUFFER_VER: u32 = struct_version(1);
pub const NV_ENC_PIC_PARAMS_VER: u32 = struct_version(6) | (1 << 31);
pub const NV_ENC_LOCK_BITSTREAM_VER: u32 = struct_version(2);
pub const NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER: u32 = struct_version(1);

pub type NVENCSTATUS = u32;

pub const NV_ENC_SUCCESS: NVENCSTATUS = 0;
pub const NV_ENC_ERR_NO_ENCODE_DEVICE: NVENCSTATUS = 1;
pub const NV_ENC_ERR_UNSUPPORTED_DEVICE: NVENCSTATUS = 2;
pub const NV_ENC_ERR_INVALID_ENCODERDEVICE: NVENCSTATUS = 3;
pub const NV_ENC_ERR_INVALID_DEVICE: NVENCSTATUS = 4;
pub const NV_ENC_ERR_DEVICE_NOT_EXIST: NVENCSTATUS = 5;
pub const NV_ENC_ERR_INVALID_PTR: NVENCSTATUS = 6;
pub const NV_ENC_ERR_INVALID_EVENT: NVENCSTATUS = 7;
pub const NV_ENC_ERR_INVALID_PARAM: NVENCSTATUS = 8;
pub const NV_ENC_ERR_INVALID_CALL: NVENCSTATUS = 9;
pub const NV_ENC_ERR_OUT_OF_MEMORY: NVENCSTATUS = 10;
pub const NV_ENC_ERR_ENCODER_NOT_INITIALIZED: NVENCSTATUS = 11;
pub const NV_ENC_ERR_UNSUPPORTED_PARAM: NVENCSTATUS = 12;
pub const NV_ENC_ERR_LOCK_BUSY: NVENCSTATUS = 13;
pub const NV_ENC_ERR_NOT_ENOUGH_BUFFER: NVENCSTATUS = 14;
pub const NV_ENC_ERR_INVALID_VERSION: NVENCSTATUS = 15;
pub const NV_ENC_ERR_MAP_FAILED: NVENCSTATUS = 16;
pub const NV_ENC_ERR_NEED_MORE_INPUT: NVENCSTATUS = 17;
pub const NV_ENC_ERR_ENCODER_BUSY: NVENCSTATUS = 18;
pub const NV_ENC_ERR_EVENT_NOT_REGISTERD: NVENCSTATUS = 19;
pub const NV_ENC_ERR_GENERIC: NVENCSTATUS = 20;
pub const NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY: NVENCSTATUS = 21;
pub const NV_ENC_ERR_UNIMPLEMENTED: NVENCSTATUS = 22;
pub const NV_ENC_ERR_RESOURCE_REGISTER_FAILED: NVENCSTATUS = 23;
pub const NV_ENC_ERR_RESOURCE_NOT_REGISTERED: NVENCSTATUS = 24;
pub const NV_ENC_ERR_RESOURCE_NOT_MAPPED: NVENCSTATUS = 25;

pub fn status_name(status: NVENCSTATUS) -> &'static str {
    match status {
        NV_ENC_SUCCESS => "NV_ENC_SUCCESS",
        NV_ENC_ERR_NO_ENCODE_DEVICE => "NV_ENC_ERR_NO_ENCODE_DEVICE",
        NV_ENC_ERR_UNSUPPORTED_DEVICE => "NV_ENC_ERR_UNSUPPORTED_DEVICE",
        NV_ENC_ERR_INVALID_ENCODERDEVICE => "NV_ENC_ERR_INVALID_ENCODERDEVICE",
        NV_ENC_ERR_INVALID_DEVICE => "NV_ENC_ERR_INVALID_DEVICE",
        NV_ENC_ERR_DEVICE_NOT_EXIST => "NV_ENC_ERR_DEVICE_NOT_EXIST",
        NV_ENC_ERR_INVALID_PTR => "NV_ENC_ERR_INVALID_PTR",
        NV_ENC_ERR_INVALID_EVENT => "NV_ENC_ERR_INVALID_EVENT",
        NV_ENC_ERR_INVALID_PARAM => "NV_ENC_ERR_INVALID_PARAM",
        NV_ENC_ERR_INVALID_CALL => "NV_ENC_ERR_INVALID_CALL",
        NV_ENC_ERR_OUT_OF_MEMORY => "NV_ENC_ERR_OUT_OF_MEMORY",
        NV_ENC_ERR_ENCODER_NOT_INITIALIZED => "NV_ENC_ERR_ENCODER_NOT_INITIALIZED",
        NV_ENC_ERR_UNSUPPORTED_PARAM => "NV_ENC_ERR_UNSUPPORTED_PARAM",
        NV_ENC_ERR_LOCK_BUSY => "NV_ENC_ERR_LOCK_BUSY",
        NV_ENC_ERR_NOT_ENOUGH_BUFFER => "NV_ENC_ERR_NOT_ENOUGH_BUFFER",
        NV_ENC_ERR_INVALID_VERSION => "NV_ENC_ERR_INVALID_VERSION",
        NV_ENC_ERR_MAP_FAILED => "NV_ENC_ERR_MAP_FAILED",
        NV_ENC_ERR_NEED_MORE_INPUT => "NV_ENC_ERR_NEED_MORE_INPUT",
        NV_ENC_ERR_ENCODER_BUSY => "NV_ENC_ERR_ENCODER_BUSY",
        NV_ENC_ERR_EVENT_NOT_REGISTERD => "NV_ENC_ERR_EVENT_NOT_REGISTERD",
        NV_ENC_ERR_GENERIC => "NV_ENC_ERR_GENERIC",
        NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY => "NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY",
        NV_ENC_ERR_UNIMPLEMENTED => "NV_ENC_ERR_UNIMPLEMENTED",
        NV_ENC_ERR_RESOURCE_REGISTER_FAILED => "NV_ENC_ERR_RESOURCE_REGISTER_FAILED",
        NV_ENC_ERR_RESOURCE_NOT_REGISTERED => "NV_ENC_ERR_RESOURCE_NOT_REGISTERED",
        NV_ENC_ERR_RESOURCE_NOT_MAPPED => "NV_ENC_ERR_RESOURCE_NOT_MAPPED",
        _ => "NV_ENC_ERR_UNKNOWN",
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GUID {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

pub const NV_ENC_CODEC_H264_GUID: GUID = GUID {
    data1: 0x6bc8_2762,
    data2: 0x4e63,
    data3: 0x4ca4,
    data4: [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf],
};
pub const NV_ENC_PRESET_P4_GUID: GUID = GUID {
    data1: 0x90a7_b826,
    data2: 0xdf06,
    data3: 0x4862,
    data4: [0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81],
};
pub const NV_ENC_PRESET_P5_GUID: GUID = GUID {
    data1: 0x21c6_e6b4,
    data2: 0x297a,
    data3: 0x4cba,
    data4: [0x99, 0x8f, 0xb6, 0xcb, 0xde, 0x72, 0xad, 0xe3],
};
pub const NV_ENC_H264_PROFILE_HIGH_GUID: GUID = GUID {
    data1: 0xe7cb_c309,
    data2: 0x4f7a,
    data3: 0x4b89,
    data4: [0xaf, 0x2a, 0xd5, 0x37, 0xc9, 0x2b, 0xe3, 0x10],
};

pub const NV_ENC_DEVICE_TYPE_CUDA: u32 = 1;
pub const NV_ENC_BUFFER_FORMAT_NV12: u32 = 1;
pub const NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR: u32 = 1;
pub const NV_ENC_INPUT_IMAGE: u32 = 0;
pub const NV_ENC_TUNING_INFO_HIGH_QUALITY: u32 = 1;
pub const NV_ENC_PARAMS_RC_CONSTQP: u32 = 0;
pub const NV_ENC_PARAMS_RC_VBR: u32 = 1;
pub const NV_ENC_PIC_STRUCT_FRAME: u32 = 1;
pub const NV_ENC_PIC_TYPE_I: u32 = 2;
pub const NV_ENC_PIC_TYPE_IDR: u32 = 3;
pub const NV_ENC_PIC_FLAG_EOS: u32 = 8;

pub const NV_ENC_CAPS_WIDTH_MAX: u32 = 16;
pub const NV_ENC_CAPS_HEIGHT_MAX: u32 = 17;
pub const NV_ENC_CAPS_WIDTH_MIN: u32 = 45;
pub const NV_ENC_CAPS_HEIGHT_MIN: u32 = 46;

pub const NV_ENC_VUI_COLOR_PRIMARIES_BT709: u32 = 1;
pub const NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709: u32 = 1;
pub const NV_ENC_VUI_MATRIX_COEFFS_BT709: u32 = 1;

pub const RC_FLAG_ENABLE_AQ: u32 = 0x0000_0008;
pub const RC_FLAG_ENABLE_LOOKAHEAD: u32 = 0x0000_0020;
pub const RC_FLAG_ENABLE_TEMPORAL_AQ: u32 = 0x0000_0100;
pub const RC_FLAG_AQ_STRENGTH_MASK: u32 = 0x0000_F000;
pub const RC_FLAG_AQ_STRENGTH_SHIFT: u32 = 12;

pub const H264_FLAG_REPEAT_SPSPPS: u32 = 0x0000_1000;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
    pub version: u32,
    pub device_type: u32,
    pub device: *mut c_void,
    pub _reserved: *mut c_void,
    pub api_version: u32,
    pub _reserved1: [u32; 253],
    pub _reserved2: [*mut c_void; 64],
}

impl Default for NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
    fn default() -> Self {
        // SAFETY: All-zeros is a valid default before setting version/fields.
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NV_ENC_CAPS_PARAM {
    pub version: u32,
    pub caps_to_query: u32,
    pub _reserved: [u32; 62],
}

impl Default for NV_ENC_CAPS_PARAM {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NV_ENC_RC_PARAMS {
    pub version: u32,
    pub rate_control_mode: u32,
    pub const_qp_inter_p: u32,
    pub const_qp_inter_b: u32,
    pub const_qp_intra: u32,
    pub average_bit_rate: u32,
    pub max_bit_rate: u32,
    pub vbv_buffer_size: u32,
    pub vbv_initial_delay: u32,
    pub flags: u32,
    pub _middle: [u8; 48],
    pub target_quality: u8,
    pub target_quality_lsb: u8,
    pub _tail: [u8; 38],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NV_ENC_CONFIG_H264_VUI_PARAMETERS {
    pub overscan_info_present_flag: u32,
    pub overscan_info: u32,
    pub video_signal_type_present_flag: u32,
    pub video_format: u32,
    pub video_full_range_flag: u32,
    pub colour_description_present_flag: u32,
    pub colour_primaries: u32,
    pub transfer_characteristics: u32,
    pub colour_matrix: u32,
    pub _tail: [u32; 19],
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_CONFIG_H264 {
    pub flags: u32,
    pub _pad_a: u32,
    pub idr_period: u32,
    pub _pad_b: [u8; 60],
    pub h264_vui_parameters: NV_ENC_CONFIG_H264_VUI_PARAMETERS,
    pub _pad_c: [u8; 8],
    pub chroma_format_idc: u32,
    pub _tail: [u8; 1596],
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_CONFIG {
    pub version: u32,
    pub profile_guid: GUID,
    pub gop_length: u32,
    pub frame_interval_p: i32,
    pub mono_chrome_encoding: u32,
    pub frame_field_mode: u32,
    pub mv_precision: u32,
    pub rc_params: NV_ENC_RC_PARAMS,
    pub h264_config: NV_ENC_CONFIG_H264,
    pub _tail: [u8; 1624],
}

impl Default for NV_ENC_CONFIG {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_PRESET_CONFIG {
    pub version: u32,
    pub _pad: u32,
    pub preset_cfg: NV_ENC_CONFIG,
    pub _tail: [u8; 1536],
}

impl Default for NV_ENC_PRESET_CONFIG {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_INITIALIZE_PARAMS {
    pub version: u32,
    pub encode_guid: GUID,
    pub preset_guid: GUID,
    pub encode_width: u32,
    pub encode_height: u32,
    pub dar_width: u32,
    pub dar_height: u32,
    pub frame_rate_num: u32,
    pub frame_rate_den: u32,
    pub enable_encode_async: u32,
    pub enable_ptd: u32,
    pub _mid_flags: [u32; 5],
    pub encode_config: *mut NV_ENC_CONFIG,
    pub max_encode_width: u32,
    pub max_encode_height: u32,
    pub _mid_gap: [u8; 32],
    pub tuning_info: u32,
    pub buffer_format: u32,
    pub _tail: [u8; 1664],
}

impl Default for NV_ENC_INITIALIZE_PARAMS {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_REGISTER_RESOURCE {
    pub version: u32,
    pub resource_type: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub sub_resource_index: u32,
    pub resource_to_register: *mut c_void,
    pub registered_resource: *mut c_void,
    pub buffer_format: u32,
    pub buffer_usage: u32,
    pub _tail: [u8; 1488],
}

impl Default for NV_ENC_REGISTER_RESOURCE {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_MAP_INPUT_RESOURCE {
    pub version: u32,
    pub sub_resource_index: u32,
    pub input_resource: *mut c_void,
    pub registered_resource: *mut c_void,
    pub mapped_resource: *mut c_void,
    pub mapped_buffer_fmt: u32,
    pub _tail: [u8; 1508],
}

impl Default for NV_ENC_MAP_INPUT_RESOURCE {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_CREATE_BITSTREAM_BUFFER {
    pub version: u32,
    pub _pad: [u32; 3],
    pub bitstream_buffer: *mut c_void,
    pub _tail: [u8; 752],
}

impl Default for NV_ENC_CREATE_BITSTREAM_BUFFER {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_PIC_PARAMS {
    pub version: u32,
    pub input_width: u32,
    pub input_height: u32,
    pub input_pitch: u32,
    pub encode_pic_flags: u32,
    pub frame_idx: u32,
    pub input_time_stamp: u64,
    pub input_duration: u64,
    pub input_buffer: *mut c_void,
    pub output_bitstream: *mut c_void,
    pub completion_event: *mut c_void,
    pub buffer_fmt: u32,
    pub picture_struct: u32,
    pub picture_type: u32,
    pub _tail: [u8; 3284],
}

impl Default for NV_ENC_PIC_PARAMS {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_LOCK_BITSTREAM {
    pub version: u32,
    pub flags: u32,
    pub output_bitstream: *mut c_void,
    pub _mid: [u8; 20],
    pub bitstream_size_in_bytes: u32,
    pub _mid2: [u8; 16],
    pub bitstream_buffer_ptr: *mut c_void,
    pub picture_type: u32,
    pub _tail: [u8; 1476],
}

impl Default for NV_ENC_LOCK_BITSTREAM {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct NV_ENC_SEQUENCE_PARAM_PAYLOAD {
    pub version: u32,
    pub in_buffer_size: u32,
    pub sps_id: u32,
    pub pps_id: u32,
    pub spspps_buffer: *mut c_void,
    pub out_spspps_payload_size: *mut u32,
    pub _tail: [u8; 1512],
}

impl Default for NV_ENC_SEQUENCE_PARAM_PAYLOAD {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

pub type PnvEncGetEncodeGUIDCount =
    unsafe extern "system" fn(*mut c_void, *mut u32) -> NVENCSTATUS;
pub type PnvEncGetEncodeGUIDs =
    unsafe extern "system" fn(*mut c_void, *mut GUID, u32, *mut u32) -> NVENCSTATUS;
pub type PnvEncGetInputFormatCount =
    unsafe extern "system" fn(*mut c_void, GUID, *mut u32) -> NVENCSTATUS;
pub type PnvEncGetInputFormats =
    unsafe extern "system" fn(*mut c_void, GUID, *mut u32, u32, *mut u32) -> NVENCSTATUS;
pub type PnvEncGetEncodeCaps =
    unsafe extern "system" fn(*mut c_void, GUID, *mut NV_ENC_CAPS_PARAM, *mut i32) -> NVENCSTATUS;
pub type PnvEncInitializeEncoder =
    unsafe extern "system" fn(*mut c_void, *mut NV_ENC_INITIALIZE_PARAMS) -> NVENCSTATUS;
pub type PnvEncCreateBitstreamBuffer =
    unsafe extern "system" fn(*mut c_void, *mut NV_ENC_CREATE_BITSTREAM_BUFFER) -> NVENCSTATUS;
pub type PnvEncDestroyBitstreamBuffer =
    unsafe extern "system" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
pub type PnvEncEncodePicture =
    unsafe extern "system" fn(*mut c_void, *mut NV_ENC_PIC_PARAMS) -> NVENCSTATUS;
pub type PnvEncLockBitstream =
    unsafe extern "system" fn(*mut c_void, *mut NV_ENC_LOCK_BITSTREAM) -> NVENCSTATUS;
pub type PnvEncUnlockBitstream =
    unsafe extern "system" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
pub type PnvEncGetSequenceParams =
    unsafe extern "system" fn(*mut c_void, *mut NV_ENC_SEQUENCE_PARAM_PAYLOAD) -> NVENCSTATUS;
pub type PnvEncMapInputResource =
    unsafe extern "system" fn(*mut c_void, *mut NV_ENC_MAP_INPUT_RESOURCE) -> NVENCSTATUS;
pub type PnvEncUnmapInputResource =
    unsafe extern "system" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
pub type PnvEncDestroyEncoder = unsafe extern "system" fn(*mut c_void) -> NVENCSTATUS;
pub type PnvEncOpenEncodeSessionEx =
    unsafe extern "system" fn(*mut NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, *mut *mut c_void) -> NVENCSTATUS;
pub type PnvEncRegisterResource =
    unsafe extern "system" fn(*mut c_void, *mut NV_ENC_REGISTER_RESOURCE) -> NVENCSTATUS;
pub type PnvEncUnregisterResource =
    unsafe extern "system" fn(*mut c_void, *mut c_void) -> NVENCSTATUS;
pub type PnvEncSetIOCudaStreams =
    unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> NVENCSTATUS;
pub type PnvEncGetEncodePresetConfigEx = unsafe extern "system" fn(
    *mut c_void,
    GUID,
    GUID,
    u32,
    *mut NV_ENC_PRESET_CONFIG,
) -> NVENCSTATUS;

#[repr(C, align(8))]
pub struct NV_ENCODE_API_FUNCTION_LIST {
    pub version: u32,
    pub _reserved: u32,
    pub _slot_01_open_session: *mut c_void,
    pub nv_enc_get_encode_guid_count: Option<PnvEncGetEncodeGUIDCount>,
    pub _slot_03: *mut c_void,
    pub _slot_04: *mut c_void,
    pub nv_enc_get_encode_guids: Option<PnvEncGetEncodeGUIDs>,
    pub nv_enc_get_input_format_count: Option<PnvEncGetInputFormatCount>,
    pub nv_enc_get_input_formats: Option<PnvEncGetInputFormats>,
    pub nv_enc_get_encode_caps: Option<PnvEncGetEncodeCaps>,
    pub _slot_09: *mut c_void,
    pub _slot_10: *mut c_void,
    pub _slot_11: *mut c_void,
    pub nv_enc_initialize_encoder: Option<PnvEncInitializeEncoder>,
    pub _slot_13: *mut c_void,
    pub _slot_14: *mut c_void,
    pub nv_enc_create_bitstream_buffer: Option<PnvEncCreateBitstreamBuffer>,
    pub nv_enc_destroy_bitstream_buffer: Option<PnvEncDestroyBitstreamBuffer>,
    pub nv_enc_encode_picture: Option<PnvEncEncodePicture>,
    pub nv_enc_lock_bitstream: Option<PnvEncLockBitstream>,
    pub nv_enc_unlock_bitstream: Option<PnvEncUnlockBitstream>,
    pub _slot_20: *mut c_void,
    pub _slot_21: *mut c_void,
    pub _slot_22: *mut c_void,
    pub nv_enc_get_sequence_params: Option<PnvEncGetSequenceParams>,
    pub _slot_24: *mut c_void,
    pub _slot_25: *mut c_void,
    pub nv_enc_map_input_resource: Option<PnvEncMapInputResource>,
    pub nv_enc_unmap_input_resource: Option<PnvEncUnmapInputResource>,
    pub nv_enc_destroy_encoder: Option<PnvEncDestroyEncoder>,
    pub _slot_29: *mut c_void,
    pub nv_enc_open_encode_session_ex: Option<PnvEncOpenEncodeSessionEx>,
    pub nv_enc_register_resource: Option<PnvEncRegisterResource>,
    pub nv_enc_unregister_resource: Option<PnvEncUnregisterResource>,
    pub _slot_33: *mut c_void,
    pub _slot_34: *mut c_void,
    pub _slot_35: *mut c_void,
    pub _slot_36: *mut c_void,
    pub _slot_37: *mut c_void,
    pub _slot_38: *mut c_void,
    pub nv_enc_set_io_cuda_streams: Option<PnvEncSetIOCudaStreams>,
    pub nv_enc_get_encode_preset_config_ex: Option<PnvEncGetEncodePresetConfigEx>,
    pub _tail: [u8; 2224],
}

impl Default for NV_ENCODE_API_FUNCTION_LIST {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

pub type NvEncodeAPIGetMaxSupportedVersion = unsafe extern "system" fn(*mut u32) -> NVENCSTATUS;
pub type NvEncodeAPICreateInstance =
    unsafe extern "system" fn(*mut NV_ENCODE_API_FUNCTION_LIST) -> NVENCSTATUS;

// Compile-time ABI layout assertions verified against NVENC 12.0 nvEncodeAPI.h.
const _: () = {
    assert!(NV_ENCODE_API_FUNCTION_LIST_VER == 0x7002_000c);
    assert!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER == 0x7001_000c);
    assert!(NV_ENC_CAPS_PARAM_VER == 0x7001_000c);
    assert!(NV_ENC_PRESET_CONFIG_VER == 0xf004_000c);
    assert!(NV_ENC_CONFIG_VER == 0xf008_000c);
    assert!(NV_ENC_INITIALIZE_PARAMS_VER == 0xf005_000c);
    assert!(NV_ENC_REGISTER_RESOURCE_VER == 0x7004_000c);
    assert!(NV_ENC_MAP_INPUT_RESOURCE_VER == 0x7004_000c);
    assert!(NV_ENC_CREATE_BITSTREAM_BUFFER_VER == 0x7001_000c);
    assert!(NV_ENC_PIC_PARAMS_VER == 0xf006_000c);
    assert!(NV_ENC_LOCK_BITSTREAM_VER == 0x7002_000c);
    assert!(NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER == 0x7001_000c);

    assert!(size_of::<NV_ENCODE_API_FUNCTION_LIST>() == 2552);
    assert!(align_of::<NV_ENCODE_API_FUNCTION_LIST>() == 8);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_get_encode_guid_count) == 16);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_get_encode_guids) == 40);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_get_input_format_count) == 48);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_get_input_formats) == 56);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_get_encode_caps) == 64);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_initialize_encoder) == 96);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_create_bitstream_buffer) == 120);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_destroy_bitstream_buffer) == 128);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_encode_picture) == 136);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_lock_bitstream) == 144);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_unlock_bitstream) == 152);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_get_sequence_params) == 184);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_map_input_resource) == 208);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_unmap_input_resource) == 216);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_destroy_encoder) == 224);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_open_encode_session_ex) == 240);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_register_resource) == 248);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_unregister_resource) == 256);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_set_io_cuda_streams) == 312);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nv_enc_get_encode_preset_config_ex) == 320);

    assert!(size_of::<NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS>() == 1552);
    assert!(offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, device_type) == 4);
    assert!(offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, device) == 8);
    assert!(offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, api_version) == 24);

    assert!(size_of::<NV_ENC_CAPS_PARAM>() == 256);
    assert!(offset_of!(NV_ENC_CAPS_PARAM, caps_to_query) == 4);

    assert!(size_of::<NV_ENC_RC_PARAMS>() == 128);
    assert!(offset_of!(NV_ENC_RC_PARAMS, rate_control_mode) == 4);
    assert!(offset_of!(NV_ENC_RC_PARAMS, average_bit_rate) == 20);
    assert!(offset_of!(NV_ENC_RC_PARAMS, max_bit_rate) == 24);
    assert!(offset_of!(NV_ENC_RC_PARAMS, flags) == 36);
    assert!(offset_of!(NV_ENC_RC_PARAMS, target_quality) == 88);
    assert!(offset_of!(NV_ENC_RC_PARAMS, target_quality_lsb) == 89);

    assert!(size_of::<NV_ENC_CONFIG_H264_VUI_PARAMETERS>() == 112);
    assert!(offset_of!(NV_ENC_CONFIG_H264_VUI_PARAMETERS, video_signal_type_present_flag) == 8);
    assert!(offset_of!(NV_ENC_CONFIG_H264_VUI_PARAMETERS, video_full_range_flag) == 16);
    assert!(offset_of!(NV_ENC_CONFIG_H264_VUI_PARAMETERS, colour_description_present_flag) == 20);
    assert!(offset_of!(NV_ENC_CONFIG_H264_VUI_PARAMETERS, colour_primaries) == 24);
    assert!(offset_of!(NV_ENC_CONFIG_H264_VUI_PARAMETERS, transfer_characteristics) == 28);
    assert!(offset_of!(NV_ENC_CONFIG_H264_VUI_PARAMETERS, colour_matrix) == 32);

    assert!(size_of::<NV_ENC_CONFIG_H264>() == 1792);
    assert!(offset_of!(NV_ENC_CONFIG_H264, idr_period) == 8);
    assert!(offset_of!(NV_ENC_CONFIG_H264, h264_vui_parameters) == 72);
    assert!(offset_of!(NV_ENC_CONFIG_H264, chroma_format_idc) == 192);

    assert!(size_of::<NV_ENC_CONFIG>() == 3584);
    assert!(offset_of!(NV_ENC_CONFIG, profile_guid) == 4);
    assert!(offset_of!(NV_ENC_CONFIG, gop_length) == 20);
    assert!(offset_of!(NV_ENC_CONFIG, frame_interval_p) == 24);
    assert!(offset_of!(NV_ENC_CONFIG, rc_params) == 40);
    assert!(offset_of!(NV_ENC_CONFIG, h264_config) == 168);

    assert!(size_of::<NV_ENC_PRESET_CONFIG>() == 5128);
    assert!(offset_of!(NV_ENC_PRESET_CONFIG, preset_cfg) == 8);

    assert!(size_of::<NV_ENC_INITIALIZE_PARAMS>() == 1808);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encode_guid) == 4);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, preset_guid) == 20);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encode_width) == 36);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encode_height) == 40);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, dar_width) == 44);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, dar_height) == 48);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, frame_rate_num) == 52);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, frame_rate_den) == 56);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, enable_encode_async) == 60);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, enable_ptd) == 64);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encode_config) == 88);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, max_encode_width) == 96);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, max_encode_height) == 100);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, tuning_info) == 136);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, buffer_format) == 140);

    assert!(size_of::<NV_ENC_REGISTER_RESOURCE>() == 1536);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, resource_type) == 4);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, width) == 8);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, height) == 12);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, pitch) == 16);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, resource_to_register) == 24);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, registered_resource) == 32);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, buffer_format) == 40);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, buffer_usage) == 44);

    assert!(size_of::<NV_ENC_MAP_INPUT_RESOURCE>() == 1544);
    assert!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, registered_resource) == 16);
    assert!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, mapped_resource) == 24);
    assert!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, mapped_buffer_fmt) == 32);

    assert!(size_of::<NV_ENC_CREATE_BITSTREAM_BUFFER>() == 776);
    assert!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, bitstream_buffer) == 16);

    assert!(size_of::<NV_ENC_PIC_PARAMS>() == 3360);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, input_width) == 4);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, input_height) == 8);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, input_pitch) == 12);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, encode_pic_flags) == 16);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, frame_idx) == 20);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, input_time_stamp) == 24);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, input_duration) == 32);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, input_buffer) == 40);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, output_bitstream) == 48);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, buffer_fmt) == 64);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, picture_struct) == 68);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, picture_type) == 72);

    assert!(size_of::<NV_ENC_LOCK_BITSTREAM>() == 1544);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, output_bitstream) == 8);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, bitstream_size_in_bytes) == 36);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, bitstream_buffer_ptr) == 56);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, picture_type) == 64);

    assert!(size_of::<NV_ENC_SEQUENCE_PARAM_PAYLOAD>() == 1544);
    assert!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, in_buffer_size) == 4);
    assert!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, sps_id) == 8);
    assert!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, pps_id) == 12);
    assert!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, spspps_buffer) == 16);
    assert!(offset_of!(NV_ENC_SEQUENCE_PARAM_PAYLOAD, out_spspps_payload_size) == 24);
};
