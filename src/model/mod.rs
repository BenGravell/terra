//! Domain types use named fields and serialize to JSON arrays in declaration order.

mod data;
mod map;
mod preferences;
mod scoring;

pub use data::{Country, Dataset, Location, Source};
pub use map::{MapPoint, MapRegion};
pub use preferences::{Minimums, Range, Settings};
pub use scoring::{Culture, Overall, Quality, Score};

pub const EPS: f64 = 1e-3;
pub const CONTINENTS: [&str; 6] = [
    "Africa",
    "Asia",
    "Europe",
    "Oceania",
    "North America",
    "South America",
];
