//! The argument pass on a device of its own (hardware or WARP): synthetic
//! records in, the commands it writes read back.

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use super::*;

fn device() -> Option<ID3D12Device> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: a plain device creation with a valid out pointer.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.ok()?;
    device
}

fn buffer(
    device: &ID3D12Device,
    heap: D3D12_HEAP_TYPE,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: a plain buffer creation.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: heap,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: flags,
                    ..Default::default()
                },
                state,
                None,
                &mut r,
            )
            .unwrap();
    }
    r.unwrap()
}

fn transition(
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Runs the pass over `args` (dwords) with `count` and returns the
/// command dwords it wrote.
fn run(
    device: &ID3D12Device,
    args: &[u32],
    _records: (u32, u32),
    count: Option<u32>,
    plan: impl Fn(u64) -> [u32; 16],
    out_dwords: usize,
) -> Vec<u32> {
    let c = make(device).expect("the pass compiles and the device takes it");
    let mut input = args.to_vec();
    let count_at = input.len() * 4;
    input.push(count.unwrap_or(0));
    let in_bytes = (input.len() * 4) as u64;
    let out_bytes = (out_dwords * 4) as u64;
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let upload = buffer(
        device,
        D3D12_HEAP_TYPE_UPLOAD,
        in_bytes,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let data = buffer(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        in_bytes,
        uav,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let out = buffer(
        device,
        D3D12_HEAP_TYPE_DEFAULT,
        out_bytes,
        uav,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let readback = buffer(
        device,
        D3D12_HEAP_TYPE_READBACK,
        out_bytes,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: D3D12 calls on live objects; the fence wait ends the GPU's
    // use of them before they drop.
    unsafe {
        let mut p = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::copy_nonoverlapping(input.as_ptr(), p.cast::<u32>(), input.len());
        upload.Unmap(0, None);
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let alloc: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .unwrap();
        list.CopyBufferRegion(&data, 0, &upload, 0, in_bytes);
        list.ResourceBarrier(&[transition(
            &data,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
        let base = data.GetGPUVirtualAddress();
        let commands = out.GetGPUVirtualAddress();
        let constants = plan(commands);
        record(
            &list,
            &c,
            &constants,
            base,
            count.map(|_| base + count_at as u64),
            commands,
            None,
        );
        list.ResourceBarrier(&[transition(
            &out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyResource(&readback, &out);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        while fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason().unwrap();
            std::thread::yield_now();
        }
        let mut p = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut p)).unwrap();
        let v = std::slice::from_raw_parts(p.cast::<u32>(), out_dwords).to_vec();
        readback.Unmap(0, None);
        v
    }
}

/// A mesh program of 64 lanes, 64 vertices of 8 dwords, 32 triangles.
fn layout(primitive_dwords: u32) -> victory_shader::emit::MeshLayout {
    victory_shader::emit::MeshLayout {
        threads: 64,
        max_vertices: 64,
        max_primitives: 32,
        vertex_dwords: 8,
        primitive_dwords,
    }
}

/// Three records of 2, 0 and 5 groups (12-byte records, 16 bytes apart);
/// the count says the first two only, or all of them without a count.
fn check(expanded: bool, count: Option<u32>) {
    let Some(device) = device() else {
        eprintln!("no D3D12 device; skipped");
        return;
    };
    let layout = layout(if expanded { 4 } else { 0 });
    let regions = regions(&layout);
    let data = 0x1_0000_0000u64;
    let records = 3;
    let draws = records * COMPUTE_STRIDE;
    let args = [2, 1, 1, 0, 0, 1, 1, 0, 5, 1, 1, 0];
    let out_dwords = ((draws + records * draw_stride(expanded)) / 4) as usize;
    let words = run(
        &device,
        &args,
        (records, 16),
        count,
        |_| {
            plan(
                (records, 16, count.is_some()),
                &layout,
                &regions,
                expanded,
                data,
                draws,
            )
        },
        out_dwords,
    );
    let n = count.unwrap_or(records);
    let groups = [2, 0, 5].map(|g| g as u64);
    let mut used = 0u64;
    let [vb, ib, pb] = layout.bytes(1);
    for i in 0..records as usize {
        let g = if (i as u32) < n { groups[i] } else { 0 };
        let c = &words[i * 10..i * 10 + 10];
        let address = |w: &[u32]| u64::from(w[0]) | u64::from(w[1]) << 32;
        assert_eq!(address(&c[0..2]), data + used * vb, "record {i}: u0");
        assert_eq!(
            address(&c[2..4]),
            data + regions.indices + used * ib,
            "record {i}: u1"
        );
        assert_eq!(
            address(&c[4..6]),
            data + regions.prims + used * pb,
            "record {i}: u2"
        );
        assert_eq!(c[6..9], [g as u32, 1, 1], "record {i}: dispatch");
        let at = (draws / 4) as usize + i * (draw_stride(expanded) / 4) as usize;
        let d = &words[at..at + (draw_stride(expanded) / 4) as usize];
        assert_eq!(address(&d[0..2]), data + used * vb, "record {i}: t0");
        let first = (used * 32 * 3) as u32;
        assert_eq!(
            d[2..6],
            [32 * 3 * g as u32, 1, first, 0],
            "record {i}: draw"
        );
        used += g;
    }
}

#[test]
fn indexed_records_get_their_own_output() {
    check(false, None);
}

#[test]
fn expanded_records_get_their_own_output() {
    check(true, None);
}

#[test]
fn records_past_the_count_run_empty() {
    check(false, Some(2));
}

#[test]
fn the_buffer_fits_its_regions() {
    for prims in [0, 4] {
        let l = layout(prims);
        let r = regions(&l);
        let [v, i, p] = l.bytes(r.capacity);
        assert!(r.indices >= v && r.prims >= r.indices + i && r.bytes >= r.prims + p);
        assert!(r.bytes <= BYTES, "{r:?}");
        assert_eq!(r.index_bytes, i);
    }
}

#[test]
fn merged_run_packs_direct_indirect_counted_and_user_data() {
    let Some(device) = device() else {
        eprintln!("no D3D12 device; skipped");
        return;
    };
    let c = make_source(&device, SOURCE_MERGE, s!("mesh_indirect_merge"))
        .expect("merge pass compiles and device accepts PSO");
    let lay = layout(0);
    let reg = regions(&lay);
    let data = 0x2_0000_0000u64;
    // 4 records across 3 items:
    // rec 0: indirect item A rec 0 (g=3, gy=1, gz=1) in buf0 @ offset 0
    // rec 1: indirect item A rec 1 (g=9, but count=1 in buf0 @ offset 32 -> culled to 0)
    // rec 2: direct DispatchMesh(4)
    // rec 3: indirect item B rec 0 (g=2, gy=1, gz=1) in buf1 @ offset 16
    let total_records = 4u32;
    let cs_ud = 4u32;
    let gfx_ud = 4u32;
    let cs_stride = cs_ud * 4 + COMPUTE_STRIDE; // 56 bytes (14 dwords)
    let gfx_stride = gfx_ud * 4 + DRAW_INDEXED_STRIDE; // 36 bytes (9 dwords)
    let draws_off = (total_records * cs_stride).next_multiple_of(256);
    let out_bytes = u64::from(draws_off + total_records * gfx_stride).next_multiple_of(256);
    let out_dwords = (out_bytes / 4) as usize;

    let buf0_words: [u32; 9] = [3, 1, 1, 0, 9, 1, 1, 0, 1]; // count=1 at byte 32
    let buf1_words: [u32; 8] = [0, 0, 0, 0, 2, 1, 1, 0]; // g=2 at byte 16

    // Build meta: 4 * 4 header dwords + 4 * 4 cs_ud dwords + 4 * 4 gfx_ud dwords
    let flags_ind_counted = 2u32 | 4u32 | 8u32 | 16u32; // counted + clamp + gy + gz, args=0, count=0
    let flags_direct = 1u32;
    let flags_buf1 = 4u32 | 8u32 | 16u32 | (1u32 << 8); // clamp + gy + gz, args_slot=1
    let mut meta_words: Vec<u32> = vec![
        flags_ind_counted, 0, 32, 2,
        flags_ind_counted | (1u32 << 24), 16, 32, 2,
        flags_direct, 4, 0, 1,
        flags_buf1, 16, 0, 1,
    ];
    for r in 0..total_records {
        meta_words.extend([0xA0 + r, 0xB0 + r, 0xC0 + r, 0xD0 + r]);
    }
    for r in 0..total_records {
        meta_words.extend([0x10 + r, 0x20 + r, 0x30 + r, 0x40 + r]);
    }

    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let upload_from = |words: &[u32]| {
        let bytes = (words.len() * 4).max(256) as u64;
        let up = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
        unsafe {
            let mut p = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).unwrap();
            std::ptr::copy_nonoverlapping(words.as_ptr(), p.cast::<u32>(), words.len());
            up.Unmap(0, None);
        }
        (up, bytes)
    };
    let (meta_up, _) = upload_from(&meta_words);
    let (b0_up, b0_len) = upload_from(&buf0_words);
    let (b1_up, b1_len) = upload_from(&buf1_words);
    let b0_gpu_buf = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, b0_len, uav, D3D12_RESOURCE_STATE_COPY_DEST);
    let b1_gpu_buf = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, b1_len, uav, D3D12_RESOURCE_STATE_COPY_DEST);
    let out = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, out_bytes, uav, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let readback = buffer(&device, D3D12_HEAP_TYPE_READBACK, out_bytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    let words = unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
        list.CopyBufferRegion(&b0_gpu_buf, 0, &b0_up, 0, b0_len);
        list.CopyBufferRegion(&b1_gpu_buf, 0, &b1_up, 0, b1_len);
        list.ResourceBarrier(&[
            transition(&b0_gpu_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&b1_gpu_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        let constants = plan_merge(total_records, &lay, &reg, data, draws_off, cs_ud, gfx_ud);
        let bufs = [b0_gpu_buf.GetGPUVirtualAddress(), b1_gpu_buf.GetGPUVirtualAddress()];
        record_merge(
            &list,
            &c,
            &constants,
            meta_up.GetGPUVirtualAddress(),
            out.GetGPUVirtualAddress(),
            None,
            &bufs,
            true,
        );
        list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyResource(&readback, &out);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        while fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason().unwrap();
            std::thread::yield_now();
        }
        let mut p = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut p)).unwrap();
        let v = std::slice::from_raw_parts(p.cast::<u32>(), out_dwords).to_vec();
        readback.Unmap(0, None);
        v
    };

    let expected_g = [3u64, 0, 4, 2];
    let [vb, ib, pb] = lay.bytes(1);
    let mut used = 0u64;
    let address = |w: &[u32]| u64::from(w[0]) | (u64::from(w[1]) << 32);
    for (r, &g) in expected_g.iter().enumerate() {
        let c = &words[r * 14..r * 14 + 14];
        let ru = r as u32;
        assert_eq!(c[0..4], [0xA0 + ru, 0xB0 + ru, 0xC0 + ru, 0xD0 + ru], "rec {r} cs_ud");
        assert_eq!(address(&c[4..6]), data + used * vb, "rec {r} u0");
        assert_eq!(address(&c[6..8]), data + reg.indices + used * ib, "rec {r} u1");
        assert_eq!(address(&c[8..10]), data + reg.prims + used * pb, "rec {r} u2");
        assert_eq!(c[10..13], [g as u32, 1, 1], "rec {r} dispatch");

        let d_base = (draws_off / 4) as usize + r * 9;
        let d = &words[d_base..d_base + 9];
        assert_eq!(d[0..4], [0x10 + ru, 0x20 + ru, 0x30 + ru, 0x40 + ru], "rec {r} gfx_ud");
        assert_eq!(
            d[4..9],
            [
                32 * 3 * g as u32,
                1,
                (used * 32 * 3) as u32,
                (used * 64) as u32,
                0,
            ],
            "rec {r} DrawIndexed args (StartIndexLocation + BaseVertexLocation)"
        );
        used += g;
    }
}

/// Verifies `async_mesh` multi-engine execution on RX 580: `ConvertMerge` +
/// `ExecuteIndirect(&signatures.compute)` with a mixed graphics/compute root
/// signature (`ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT` + `VISIBILITY_VERTEX`/`PIXEL`/`ALL`)
/// runs cleanly on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue, hands off via `COMMON`
/// + fence to a `D3D12_COMMAND_LIST_TYPE_DIRECT` queue, and produces exact output.
#[test]
fn async_compute_queue_runs_convert_and_indirect_dispatch_with_graphics_rootsig() {
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    let Some(device) = (|| -> Option<ID3D12Device> {
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter1 = factory.EnumAdapters1(0).ok()?;
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(
                &adapter,
                windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0,
                &mut dev,
            )
            .ok()?;
            dev
        }
    })() else {
        return;
    };

    let c = make_source(&device, SOURCE_MERGE, s!("mesh_indirect_merge")).expect("ConvertMerge PSO");
    // Build a compute shader + mixed graphics/compute root signature mirroring `HostPipeline`
    // (`u0-u2` ALL, `t0-t2` VERTEX, `b0` PIXEL, `ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT`).
    let worker_hlsl = r#"
#define WRS "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT), RootConstants(num32BitConstants=4, b0, space=8, visibility=SHADER_VISIBILITY_ALL), RootConstants(num32BitConstants=4, b0, space=0, visibility=SHADER_VISIBILITY_PIXEL), UAV(u0, space=99, visibility=SHADER_VISIBILITY_ALL), UAV(u1, space=99, visibility=SHADER_VISIBILITY_ALL), UAV(u2, space=99, visibility=SHADER_VISIBILITY_ALL), SRV(t0, space=99, visibility=SHADER_VISIBILITY_VERTEX), SRV(t1, space=99, visibility=SHADER_VISIBILITY_VERTEX), SRV(t2, space=99, visibility=SHADER_VISIBILITY_VERTEX)"
cbuffer Ud : register(b0, space8) { uint4 ud; };
RWByteAddressBuffer out_v : register(u0, space99);
RWByteAddressBuffer out_i : register(u1, space99);
RWByteAddressBuffer out_p : register(u2, space99);
[RootSignature(WRS)]
[numthreads(1, 1, 1)]
void main(uint3 gid : SV_GroupID) {
    out_v.Store(gid.x * 16u, ud.x + gid.x + 1u);
    out_i.Store(gid.x * 12u, ud.y + gid.x * 3u);
}
"#;
    let worker = make_source(&device, worker_hlsl, s!("async_worker")).expect("worker PSO");
    let sigs = signatures(&device, &worker.root, [2, 3, 4], 5, false, Some((0, 4)), None)
        .expect("indirect signatures");

    let lay = victory_shader::emit::MeshLayout {
        threads: 64,
        max_vertices: 4,
        max_primitives: 1,
        vertex_dwords: 4,
        primitive_dwords: 0,
    };
    let reg = regions_capped(&lay, 64 << 10);
    let draws_off = (2 * COMPUTE_STRIDE).next_multiple_of(256);

    unsafe {
        let mk_buf = |heap: D3D12_HEAP_TYPE, bytes: u64, uav: bool, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: bytes,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut r,
                )
                .unwrap();
            r.unwrap()
        };

        // Two direct-style records (`g = 3` and `g = 2`).
        let meta_words: [u32; 8] = [1, 3, 0, 1, 1, 2, 0, 1];
        let meta_up = mk_buf(D3D12_HEAP_TYPE_UPLOAD, 256, false, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut p = std::ptr::null_mut();
        meta_up.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::copy_nonoverlapping(meta_words.as_ptr(), p.cast::<u32>(), meta_words.len());
        meta_up.Unmap(0, None);

        let data_buf = mk_buf(D3D12_HEAP_TYPE_DEFAULT, reg.bytes.max(4096), true, D3D12_RESOURCE_STATE_COMMON);
        let cmd_buf = mk_buf(D3D12_HEAP_TYPE_DEFAULT, 4096, true, D3D12_RESOURCE_STATE_COMMON);
        let readback = mk_buf(D3D12_HEAP_TYPE_READBACK, reg.bytes.max(4096), false, D3D12_RESOURCE_STATE_COPY_DEST);

        let direct_q: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
            .unwrap();
        let compute_q: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
            .unwrap();
        let c2d_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let done_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

        let c_alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).unwrap();
        let c_list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &c_alloc, None).unwrap();

        let transition = |r: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(r.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };

        c_list.ResourceBarrier(&[
            transition(&data_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(&cmd_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        let plan = plan_merge(2, &lay, &reg, data_buf.GetGPUVirtualAddress(), draws_off, 0, 0);
        record_merge(
            &c_list,
            &c,
            &plan,
            meta_up.GetGPUVirtualAddress(),
            cmd_buf.GetGPUVirtualAddress(),
            None,
            &[],
            true,
        );
        c_list.ResourceBarrier(&[transition(&cmd_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]);

        c_list.SetComputeRootSignature(&worker.root);
        c_list.SetPipelineState(&worker.pso);
        let ud: [u32; 4] = [100, 200, 0, 0];
        c_list.SetComputeRoot32BitConstants(0, 4, ud.as_ptr().cast(), 0);
        c_list.ExecuteIndirect(&sigs.compute, 2, &cmd_buf, 0, None, 0);

        c_list.ResourceBarrier(&[
            transition(&data_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON),
            transition(&cmd_buf, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON),
        ]);
        c_list.Close().expect("COMPUTE command list must close cleanly");

        let d_alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let d_list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &d_alloc, None).unwrap();
        let read_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDEX_BUFFER;
        d_list.ResourceBarrier(&[
            transition(&data_buf, D3D12_RESOURCE_STATE_COMMON, read_state),
            transition(&cmd_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
        ]);
        d_list.ResourceBarrier(&[
            transition(&data_buf, read_state, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&cmd_buf, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON),
        ]);
        d_list.CopyBufferRegion(&readback, 0, &data_buf, 0, reg.bytes);
        d_list.ResourceBarrier(&[transition(&data_buf, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        d_list.Close().expect("DIRECT command list must close cleanly");

        compute_q.ExecuteCommandLists(&[Some(c_list.cast().unwrap())]);
        compute_q.Signal(&c2d_fence, 1).unwrap();
        direct_q.Wait(&c2d_fence, 1).unwrap();
        direct_q.ExecuteCommandLists(&[Some(d_list.cast().unwrap())]);
        direct_q.Signal(&done_fence, 1).unwrap();
        while done_fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason().unwrap();
            std::thread::yield_now();
        }
        device.GetDeviceRemovedReason().unwrap();

        let mut rp = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut rp)).unwrap();
        let words = std::slice::from_raw_parts(rp.cast::<u32>(), (reg.bytes / 4) as usize);
        // Record 0 (`g = 3`, `used = 0`): groups 0, 1, 2 at byte offsets 0, 16, 32 (4 vertices * 16 bytes = 64 bytes/group!)
        // Wait: lay.bytes(1)[0] = 4 * 4 * 4 = 64 bytes (16 dwords) per group; worker wrote gid.x * 16u bytes (4 dwords)!
        assert_eq!(words[0], 101, "rec0 gid0 vtx");
        assert_eq!(words[4], 102, "rec0 gid1 vtx");
        assert_eq!(words[8], 103, "rec0 gid2 vtx");
        // Record 1 (`g = 2`, `used = 3` -> base + 3 * 64 bytes = dword 48):
        assert_eq!(words[48], 101, "rec1 gid0 vtx");
        assert_eq!(words[52], 102, "rec1 gid1 vtx");
        let ib_dword = (reg.indices / 4) as usize;
        assert_eq!(words[ib_dword], 200, "rec0 gid0 idx");
        assert_eq!(words[ib_dword + 3], 203, "rec0 gid1 idx");
        assert_eq!(words[ib_dword + 9], 200, "rec1 gid0 idx");
        assert_eq!(words[ib_dword + 12], 203, "rec1 gid1 idx");
        readback.Unmap(0, None);
    }
}

/// Verifies `ConvertFlat` (`SOURCE_FLAT`, `ei_flat=1`) on the host GPU:
/// packs 4 records (groups 2, 0, 5, skipped=3 -> total 7) with distinct
/// `cs_ud` (8 dwords) and `gfx_ud` (4 dwords) into 1 `Dispatch`, 1 `DrawIndexed`,
/// `end[0..64]` (padded with `u32::MAX`), `start[0..64]`, `cs_ud` at +512,
/// and `gfx_ud` at +8704.
#[test]
fn convert_flat_writes_single_dispatch_draw_and_table_layout() {
    let Some(device) = device() else {
        eprintln!("no D3D12 device; skipped");
        return;
    };
    let c = make_source(&device, SOURCE_FLAT, s!("mesh_indirect_flat"))
        .expect("SOURCE_FLAT compiles");
    let lay = layout(0); // 64 vtx, 32 prims
    let reg = regions(&lay);
    let total_records = 4u32;
    let cs_ud_dwords = 8u32;
    let gfx_ud_dwords = 4u32;
    let out_bytes = flat_commands_len(total_records, cs_ud_dwords, gfx_ud_dwords);
    assert_eq!(out_bytes, 256 + 8704 + 4 * 128);

    // 4 records: direct g=2, direct g=0, direct g=5, direct g=3 with skip bit 32 set.
    let mut meta: Vec<u32> = vec![
        1, 2, 0, 1,
        1, 0, 0, 1,
        1, 5, 0, 1,
        1 | 32, 3, 0, 1,
    ];
    for r in 0..total_records {
        for k in 0..cs_ud_dwords {
            meta.push(0x1000 + r * 0x100 + k);
        }
    }
    for r in 0..total_records {
        for j in 0..gfx_ud_dwords {
            meta.push(0x2000 + r * 0x100 + j);
        }
    }
    let meta_bytes = (meta.len() * 4) as u64;
    let meta_up = buffer(
        &device,
        D3D12_HEAP_TYPE_UPLOAD,
        meta_bytes,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    );
    let out = buffer(
        &device,
        D3D12_HEAP_TYPE_DEFAULT,
        out_bytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    let readback = buffer(
        &device,
        D3D12_HEAP_TYPE_READBACK,
        out_bytes,
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    unsafe {
        let mut p = std::ptr::null_mut();
        meta_up.Map(0, None, Some(&mut p)).unwrap();
        std::ptr::copy_nonoverlapping(meta.as_ptr(), p.cast::<u32>(), meta.len());
        meta_up.Unmap(0, None);

        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let alloc: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .unwrap();
        let plan = plan_flat(total_records, &lay, &reg, cs_ud_dwords, gfx_ud_dwords);
        record_flat(
            &list,
            &c,
            &plan,
            meta_up.GetGPUVirtualAddress(),
            out.GetGPUVirtualAddress(),
            None,
            &[],
            true,
        );
        list.ResourceBarrier(&[transition(
            &out,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        list.CopyResource(&readback, &out);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        while fence.GetCompletedValue() < 1 {
            device.GetDeviceRemovedReason().unwrap();
            std::thread::yield_now();
        }
        let mut rp = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut rp)).unwrap();
        let words = std::slice::from_raw_parts(rp.cast::<u32>(), (out_bytes / 4) as usize);

        // Offset 0: Dispatch(7, 1, 1)
        assert_eq!(&words[0..3], &[7, 1, 1], "single flattened dispatch");
        // Offset 16 (dword 4): DrawIndexed(32 * 3 * 7 = 672, 1, 0, 0, 0)
        assert_eq!(&words[4..9], &[672, 1, 0, 0, 0], "single flattened draw");

        // Flat table at byte offset 256 (dword 64):
        let tbl = 64usize;
        // end[0..4] = [2, 2, 7, 7], end[4..64] = u32::MAX
        assert_eq!(&words[tbl..tbl + 4], &[2, 2, 7, 7], "end prefix sums");
        assert!(
            words[tbl + 4..tbl + 64].iter().all(|&v| v == u32::MAX),
            "end padding must be u32::MAX"
        );
        // start[0..4] = [0, 2, 2, 7], start[4..64] = 0
        assert_eq!(
            &words[tbl + 64..tbl + 68],
            &[0, 2, 2, 7],
            "start prefix sums"
        );
        assert!(
            words[tbl + 68..tbl + 128].iter().all(|&v| v == 0),
            "start padding must be 0"
        );
        // cs_ud at tbl + 128 + r * 32
        for r in 0..total_records as usize {
            let base = tbl + 128 + r * 32;
            for k in 0..cs_ud_dwords as usize {
                assert_eq!(words[base + k], 0x1000 + (r as u32) * 0x100 + k as u32);
            }
        }
        // gfx_ud at tbl + 2176 + r * 32 (8704 / 4 = 2176)
        for r in 0..total_records as usize {
            let base = tbl + 2176 + r * 32;
            for j in 0..gfx_ud_dwords as usize {
                assert_eq!(words[base + j], 0x2000 + (r as u32) * 0x100 + j as u32);
            }
        }
        readback.Unmap(0, None);
    }
}
