use std::fs::{self, File, OpenOptions, TryLockError};
use std::path::Path;

use crate::error::{CliError, CliResult};

pub const LOCK_FILENAME: &str = "workspace.lock";

/// Exclusive single-writer advisory lock scoped to a `.llmfont-work/` directory.
/// Released automatically when dropped.
#[derive(Debug)]
pub struct WorkspaceLock {
    _file: File,
}

impl WorkspaceLock {
    /// Attempt to acquire the exclusive writer lock without blocking.
    pub fn try_acquire(work_dir: impl AsRef<Path>) -> CliResult<Self> {
        let dir = work_dir.as_ref();
        fs::create_dir_all(dir)?;
        let path = dir.join(LOCK_FILENAME);
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        match file.try_lock() {
            Ok(()) => Ok(Self { _file: file }),
            Err(TryLockError::WouldBlock) => Err(CliError::WorkspaceLocked { path }),
            Err(TryLockError::Error(err)) => Err(CliError::Io(err)),
        }
    }
}

impl Drop for WorkspaceLock {
    fn drop(&mut self) {
        // Explicitly release the BSD `flock` on the shared open file description immediately
        // on drop so a concurrent `fork()`/`exec()` window in another thread cannot hold the
        // advisory lock past `drop(session)` on macOS.
        let _ = self._file.unlock();
    }
}
