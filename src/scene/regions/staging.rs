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
