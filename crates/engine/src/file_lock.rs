//! Exclusive advisory locks on whole files. `std`'s `File::try_lock` is `Unsupported` on
//! Android, whose libc has the same `flock` `std` uses on Linux.
//!
//! The OS drops such a lock when its process ends, however it ends, so no lock outlives a
//! crash, and nothing reads a lock file's contents or asks whether it exists.

use std::fs::{File, OpenOptions, TryLockError};
use std::io;
use std::path::Path;

/// Take the lock on `file` without waiting; closing it, or [`unlock`], gives it back.
pub fn try_lock(file: &File) -> Result<(), TryLockError> {
    #[cfg(target_os = "android")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor stays open while `file` is borrowed.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        Err(if error.kind() == io::ErrorKind::WouldBlock {
            TryLockError::WouldBlock
        } else {
            TryLockError::Error(error)
        })
    }
    #[cfg(not(target_os = "android"))]
    file.try_lock()
}

/// Give back the lock on `file`.
pub fn unlock(file: &File) -> io::Result<()> {
    #[cfg(target_os = "android")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: as in `try_lock`.
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(not(target_os = "android"))]
    file.unlock()
}

/// An exclusive lock on a file, held for as long as the value lives; the file is never
/// removed.
#[derive(Debug)]
pub struct FileLock(File);

impl FileLock {
    /// The lock on `path`, created empty if missing, or `None` while another holder — in
    /// this process or another — has it.
    pub fn try_take(path: &Path) -> io::Result<Option<Self>> {
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)?;
        match try_lock(&file) {
            Ok(()) => Ok(Some(Self(file))),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(error)) => Err(error),
        }
    }
}

impl Drop for FileLock {
    /// Unlocked, not only closed: a process spawned meanwhile shares the descriptor until it
    /// execs, and closing ours would leave the lock held by its copy.
    fn drop(&mut self) {
        let _ = unlock(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lock_is_one_holder_s_until_it_is_dropped() {
        let dir = std::env::temp_dir().join(format!("file_lock_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".lock");
        let held = FileLock::try_take(&path).unwrap().unwrap();
        assert!(FileLock::try_take(&path).unwrap().is_none());
        drop(held);
        assert!(path.exists());
        assert!(FileLock::try_take(&path).unwrap().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
