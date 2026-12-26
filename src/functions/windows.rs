#[allow(unused_imports)]
use super::*;

use std::mem::size_of;

// Windows-specific imports
#[repr(C)]
#[allow(non_snake_case)]
#[allow(clippy::upper_case_acronyms)]
pub struct MEMORYSTATUSEX {
  pub dwLength: u32,
  pub dwMemoryLoad: u32,
  pub ullTotalPhys: u64,
  pub ullAvailPhys: u64,
  pub ullTotalPageFile: u64,
  pub ullAvailPageFile: u64,
  pub ullTotalVirtual: u64,
  pub ullAvailVirtual: u64,
  pub ullAvailExtendedVirtual: u64,
}

#[link(name = "kernel32")]
unsafe extern "system" {
  fn GlobalMemoryStatusEx(lpBuffer: *mut MEMORYSTATUSEX) -> i32;
}

pub fn get_memory_status() -> Option<MEMORYSTATUSEX> {
  unsafe {
    let mut mem_status = MEMORYSTATUSEX {
      dwLength: size_of::<MEMORYSTATUSEX>() as u32,
      dwMemoryLoad: 0,
      ullTotalPhys: 0,
      ullAvailPhys: 0,
      ullTotalPageFile: 0,
      ullAvailPageFile: 0,
      ullTotalVirtual: 0,
      ullAvailVirtual: 0,
      ullAvailExtendedVirtual: 0,
    };

    if GlobalMemoryStatusEx(&raw mut mem_status) == 0 {
      return None;
    }

    Some(mem_status)
  }
}

#[repr(C)]
#[allow(non_snake_case)]
pub struct PROCESS_MEMORY_COUNTERS {
  pub cb: u32,
  pub PageFaultCount: u32,
  pub PeakWorkingSetSize: usize,
  pub WorkingSetSize: usize,
  pub QuotaPeakPagedPoolUsage: usize,
  pub QuotaPagedPoolUsage: usize,
  pub QuotaPeakNonPagedPoolUsage: usize,
  pub QuotaNonPagedPoolUsage: usize,
  pub PagefileUsage: usize,
  pub PeakPagefileUsage: usize,
}

#[link(name = "psapi")]
unsafe extern "system" {
  fn GetProcessMemoryInfo(
    hProcess: isize,
    lpBuffer: *mut PROCESS_MEMORY_COUNTERS,
    cb: u32,
  ) -> i32;
}

pub fn get_process_memory_counters() -> Option<PROCESS_MEMORY_COUNTERS> {
  unsafe {
    let cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    let mut counters = PROCESS_MEMORY_COUNTERS {
      cb,
      PageFaultCount: 0,
      PeakWorkingSetSize: 0,
      WorkingSetSize: 0,
      QuotaPeakPagedPoolUsage: 0,
      QuotaPagedPoolUsage: 0,
      QuotaPeakNonPagedPoolUsage: 0,
      QuotaNonPagedPoolUsage: 0,
      PagefileUsage: 0,
      PeakPagefileUsage: 0,
    };

    if GetProcessMemoryInfo(-1, &raw mut counters, cb) == 0 {
      return None;
    }

    Some(counters)
  }
}

#[repr(C)]
#[allow(non_snake_case)]
struct PROCESS_BASIC_INFORMATION {
  ExitStatus: i32,
  PebBaseAddress: isize,
  AffinityMask: isize,
  BasePriority: i32,
  UniqueProcessId: isize,
  InheritedFromUniqueProcessId: isize,
}

#[link(name = "ntdll")]
unsafe extern "system" {
  fn NtQueryInformationProcess(
    ProcessHandle: isize,
    ProcessInformationClass: u32,
    ProcessInformation: *mut PROCESS_BASIC_INFORMATION,
    ProcessInformationLength: u32,
    ReturnLength: *mut u32,
  ) -> i32;
}

pub fn getppid() -> isize {
  unsafe {
    let mut length = 0u32;
    let mut info = PROCESS_BASIC_INFORMATION {
      ExitStatus: 0,
      PebBaseAddress: 0,
      AffinityMask: 0,
      BasePriority: 0,
      UniqueProcessId: 0,
      InheritedFromUniqueProcessId: 0,
    };
    let pbi_length = size_of::<PROCESS_BASIC_INFORMATION>() as u32;

    let status = NtQueryInformationProcess(
      -1,
      0,
      &raw mut info,
      pbi_length,
      &raw mut length,
    );
    if status >= 0 && length == pbi_length {
      info.InheritedFromUniqueProcessId
    } else {
      -1
    }
  }
}

#[repr(C)]
#[allow(non_snake_case)]
#[derive(Clone, Copy, Default)]
struct FILETIME {
  dwLowDateTime: u32,
  dwHighDateTime: u32,
}

impl FILETIME {
  /// A duration counted in units of 100 ns.
  fn seconds(self) -> f64 {
    let ticks =
      (u64::from(self.dwHighDateTime) << 32) | u64::from(self.dwLowDateTime);
    ticks as f64 * 1e-7
  }
}

#[link(name = "kernel32")]
unsafe extern "system" {
  fn GetProcessTimes(
    hProcess: isize,
    lpCreationTime: *mut FILETIME,
    lpExitTime: *mut FILETIME,
    lpKernelTime: *mut FILETIME,
    lpUserTime: *mut FILETIME,
  ) -> i32;
}

/// CPU seconds (user + kernel) spent by the current process, which Windows
/// counts in clock ticks of about 16 ms.
pub fn process_cpu_time() -> Option<f64> {
  let mut creation = FILETIME::default();
  let mut exit = FILETIME::default();
  let mut kernel = FILETIME::default();
  let mut user = FILETIME::default();
  // -1 is the pseudo handle of the current process.
  let ok = unsafe {
    GetProcessTimes(
      -1,
      &raw mut creation,
      &raw mut exit,
      &raw mut kernel,
      &raw mut user,
    )
  };
  (ok != 0).then(|| kernel.seconds() + user.seconds())
}
