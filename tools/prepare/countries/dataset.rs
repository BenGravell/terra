use super::Result;
use terra::model::{Country, Dataset};

pub(super) fn build(countries: Vec<Country>) -> Result<Dataset> {
    let data = Dataset {
        countries: countries.into_iter().filter(|c| !c.id.is_empty()).collect(),
    };
    Dataset::parse(&serde_json::to_string(&data)?)?;
    Ok(data)
}
