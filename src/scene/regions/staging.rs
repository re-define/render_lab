//! Admission on the residency thread. Reservations survive I/O completion until the reply is consumed.
use super::*;
#[derive(Default)]
pub(super) struct Budget {
    pub used: usize,
    pub peak: usize,
    pub deferred: usize,
    pub limit: usize,
}
impl Budget {
    pub fn reserve(&mut self, bytes: usize) -> Result<bool> {
        ensure!(
            bytes <= self.limit,
            "stream item needs {bytes} staging bytes, budget is {}",
            self.limit
        );
        if bytes > self.limit - self.used {
            self.deferred += 1;
            return Ok(false);
        }
        self.used += bytes;
        self.peak = self.peak.max(self.used);
        Ok(true)
    }
    pub fn release(&mut self, bytes: usize) {
        self.used -= bytes;
    }
}

/// One admission/retirement protocol for region directories, proxy packages, visual
/// sectors and fine placement pages. A submitted read keeps its bytes until consumed.
#[derive(Default)]
pub(super) struct Requests {
    pub pending: BTreeMap<usize, usize>,
    pub failures: BTreeMap<usize, (Instant, anyhow::Error)>,
}
impl Requests {
    pub fn eligible(&self, id: usize, now: Instant) -> bool {
        !self.pending.contains_key(&id)
            && self
                .failures
                .get(&id)
                .is_none_or(|(retry, _)| *retry <= now)
    }
    pub fn admit(
        &mut self,
        budget: &mut Budget,
        id: usize,
        bytes: usize,
        now: Instant,
        retry_ms: u64,
    ) -> bool {
        if !self.eligible(id, now) {
            return false;
        }
        match budget.reserve(bytes) {
            Ok(true) => {
                self.pending.insert(id, bytes);
                true
            }
            Ok(false) => false,
            Err(e) => {
                self.failed(id, now, retry_ms, e);
                false
            }
        }
    }
    pub fn complete(&mut self, budget: &mut Budget, id: usize) {
        budget.release(
            self.pending
                .remove(&id)
                .expect("unreserved region read reply"),
        );
    }
    pub fn failed(&mut self, id: usize, now: Instant, retry_ms: u64, e: anyhow::Error) {
        self.failures
            .insert(id, (now + Duration::from_millis(retry_ms), e));
    }
}
