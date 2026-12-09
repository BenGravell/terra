use serde::Deserialize;

#[derive(Deserialize)]
pub struct Source {
    pub name: String,
    pub url: String,
    pub year: String,
    pub license: String,
    pub license_url: String,
    pub additional_license: Option<LicenseLink>,
}

#[derive(Deserialize)]
pub struct LicenseLink {
    pub label: String,
    pub url: String,
}
