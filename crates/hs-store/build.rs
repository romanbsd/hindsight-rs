fn main() {
    // SQLx embeds the migrations at compile time; track newly added files too.
    println!("cargo:rerun-if-changed=../../migrations");
}
