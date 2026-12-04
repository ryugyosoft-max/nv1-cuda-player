// Compiles the CUDA voice kernel to PTX with nvcc and links the CUDA driver API.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let cuda = env::var("CUDA_PATH").expect("CUDA_PATH not set (install the CUDA Toolkit)");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("nv1_voices.ptx");
    println!("cargo:rerun-if-changed=src/nv1_voices.cu");
    // nvcc needs MSVC's cl.exe (and its INCLUDE/LIB environment) even for -ptx
    let cl = cc::windows_registry::find_tool("x86_64-pc-windows-msvc", "cl.exe").expect("MSVC cl.exe not found");
    let mut cmd = Command::new(PathBuf::from(&cuda).join("bin").join("nvcc.exe"));
    for (k, v) in cl.get_envs() { cmd.env(k, v); }
    let st = cmd
        .arg("-ccbin").arg(cl.path().parent().unwrap())
        .args(["-ptx", "-O3", "-std=c++17", "-arch=compute_75", "src/nv1_voices.cu", "-o"])
        .arg(&out)
        .status()
        .expect("failed to run nvcc");
    assert!(st.success(), "nvcc failed");
}
