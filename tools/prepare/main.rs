#[path = "sources/catalog.rs"]
mod catalog;
#[path = "countries/countries.rs"]
mod countries;
#[path = "countries/country.rs"]
mod country;
#[path = "output/coverage.rs"]
mod coverage;
#[path = "countries/dataset.rs"]
mod dataset;
#[path = "sources/input.rs"]
mod input;
#[path = "map/map.rs"]
mod map;
#[path = "map/map_input.rs"]
mod map_input;
#[path = "sources/normalization.rs"]
mod normalization;
#[path = "output/output.rs"]
mod output;
mod prepare;
#[path = "sources/raw.rs"]
mod raw;
#[path = "sources/source.rs"]
mod source;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let check = std::env::args().any(|a| a == "--check");
    prepare::run(root, check)
}
