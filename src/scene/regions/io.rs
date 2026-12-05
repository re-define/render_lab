//! Disk reads share two priority-scheduled workers across worlds. Admission and publication stay on the world thread.
use anyhow::Result;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::{
    collections::VecDeque,
    sync::{Arc, LazyLock, Mutex, mpsc},
};

#[derive(Clone, Copy)]
pub(super) enum Priority {
    Contact,
    Visible,
    Fine,
    Prefetch,
}
type Task = Box<dyn FnOnce() + Send>;
static QUEUES: Mutex<[VecDeque<Task>; 4]> = Mutex::new([const { VecDeque::new() }; 4]);

static POOL: LazyLock<Result<ThreadPool, rayon::ThreadPoolBuildError>> = LazyLock::new(|| {
    ThreadPoolBuilder::new()
        .num_threads(2)
        .thread_name(|i| format!("lab-region-io-{i}"))
        .build()
});

pub(super) type Reply<T> = (usize, Result<T>);
type ReadJob<J, R> = dyn Fn(J, &mpsc::Sender<Reply<R>>) + Send + Sync;
pub(super) struct Loader<J, R> {
    pool: &'static ThreadPool,
    read: Arc<ReadJob<J, R>>,
    send: mpsc::Sender<Reply<R>>,
    pub replies: mpsc::Receiver<Reply<R>>,
}
impl<J: Send + 'static, R: Send + 'static> Loader<J, R> {
    pub fn new(read: impl Fn(J, &mpsc::Sender<Reply<R>>) + Send + Sync + 'static) -> Result<Self> {
        let pool = POOL
            .as_ref()
            .map_err(|e| anyhow::anyhow!("starting regional I/O: {e}"))?;
        let (send, replies) = mpsc::channel();
        Ok(Self {
            pool,
            read: Arc::new(read),
            send,
            replies,
        })
    }
    pub fn submit(&self, priority: Priority, job: J) {
        // A queued read from an unloaded world must not keep its archive alive.
        let read = Arc::downgrade(&self.read);
        let send = self.send.clone();
        QUEUES.lock().unwrap()[priority as usize].push_back(Box::new(move || {
            if let Some(read) = read.upgrade() {
                read(job, &send);
            }
        }));
        self.pool.spawn_fifo(|| {
            let task = QUEUES
                .lock()
                .unwrap()
                .iter_mut()
                .find_map(VecDeque::pop_front);
            if let Some(task) = task {
                task();
            }
        });
    }
}
