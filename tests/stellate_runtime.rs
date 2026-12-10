#![cfg(feature = "stellate")]
//! Count allocations across all participants, including the persistent workers.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Barrier,
    },
};
use visers_nano::{encode_stellate_single_rgb, StellateEncoder, StellateOutputs, StellateSpinPool};

struct Counter;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counter = Counter;

#[test]
fn allocation_free_and_bit_exact_across_workers_and_callers() {
    let model = Arc::new(StellateEncoder::baked().unwrap());
    let mut ws = model.workspace();
    let frames = [
        include_bytes!("fixtures/stellate/art-12177.ppm").as_slice(),
        include_bytes!("fixtures/stellate/photo-357081.ppm").as_slice(),
    ]
    .map(|p| p.strip_prefix(b"P6\n128 128\n255\n").unwrap());
    let refs = frames.map(|rgb| encode_stellate_single_rgb(rgb).unwrap());
    let pool = StellateSpinPool::new(Arc::clone(&model), 3);
    let mut batch = [StellateOutputs::default(), StellateOutputs::default()];
    pool.encode_batch(&frames, &mut ws, &mut batch).unwrap();
    assert_eq!(batch, refs);

    let before = ALLOCS.load(Ordering::Relaxed);
    model
        .encode_rgb_scalar(frames[0], &mut ws, &mut batch[0])
        .unwrap();
    model.encode_rgb(frames[1], &mut ws, &mut batch[0]).unwrap();
    let single = encode_stellate_single_rgb(frames[0]).unwrap();
    pool.encode_batch(&frames, &mut ws, &mut batch).unwrap();
    assert_eq!(ALLOCS.load(Ordering::Relaxed) - before, 0);
    assert_eq!(single, refs[0]);
    assert_eq!(batch, refs);

    assert!(pool
        .encode_batch(&frames, &mut ws, &mut batch[..1])
        .is_err());
    assert!(pool
        .encode_batch(&[frames[1], &[]], &mut ws, &mut batch)
        .is_err());
    pool.encode_batch(&[], &mut ws, &mut batch).unwrap();
    assert_eq!(batch, refs);
    let start = Barrier::new(2);
    std::thread::scope(|s| {
        for j in 0..2 {
            let (pool, model, start, refs) = (&pool, &model, &start, &refs);
            s.spawn(move || {
                let mut ws = model.workspace();
                let mut rows = [StellateOutputs::default(), StellateOutputs::default()];
                start.wait();
                for _ in 0..2 {
                    pool.encode_batch(&[frames[j], frames[1 - j]], &mut ws, &mut rows)
                        .unwrap();
                    assert_eq!(rows[0], refs[j]);
                    assert_eq!(rows[1], refs[1 - j]);
                }
            });
        }
    });
}
