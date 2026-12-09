# Data provenance

Country inputs are pinned in `data/raw/`.
Each file's hash, source URL, observation year where known, column mapping, units, transformation, and license are
recorded in [catalog.toml](catalog.toml).
[LICENSE](../LICENSE) contains code copyright and license notices; they do not establish a blanket license for upstream
datasets.
Unknown upstream terms remain marked unknown.

The world geometry is Natural Earth **5.1.2**, `geojson/ne_110m_admin_0_countries.geojson`, from the
[tagged dataset](https://github.com/nvkelso/natural-earth-vector/tree/v5.1.2).
The catalog records the downloaded file's checksum and Natural Earth's terms of use.
Geometry retains the source's geographic conventions and boundaries; the app does not independently adjudicate them.

Sources are joined by country name.
Unmatched incomplete rows appear in `coverage.json`; a complete scoring row without an ISO ID is an error.
Map ISO exceptions use `ISO_A3_EH`, then `ISO_A3`, then `ADM0_A3`; Kosovo's `KOS` maps to `XKX`.

Known source limitations:

- Happy Planet is from 2019, Social Progress from 2022, and Human Freedom averages 2015–2020 from the 2022 release.
  Culture/language/climate sources have mixed or incompletely recorded observation dates.
- Country temperature mostly represents 1961–1990.
  Denmark and Norway use mainland-oriented World Bank Climate Knowledge Portal values because remote land holdings skew
  country-wide averages.
- Sunshine represents the median of available cities, not an area-weighted national measurement.
  The checked-in country-level summary is the frozen input; city-level wrangling is not part of the app.
- Full scoring eligibility requires climate data even without active climate constraints.
  This excludes some otherwise comparable countries.
- Missing values stay missing.
  Countries without complete scoring data remain neutral on the map.
  At this resolution Malta and Singapore are represented by their coordinates; all eligible countries have a location
  marker.
- These are national aggregate indices, not predictions of any individual's life or descriptions of every person in a
  country.

The map uses a fixed equirectangular projection.
Polygons, holes, and multipolygons are triangulated offline with `earcutr`; the Natural Earth file already splits island
polygons at the antimeridian.
No online tile service or runtime GIS server is used.

## Source dates

- **Hofstede dimensions.** All six scores for each of the 118 pinned records match the publisher's 4 May 2022 archive.
  The publisher revised several country scores on 2 May 2022.
  The scores draw on surveys from different years.
  [Archived Hofstede Insights data](https://web.archive.org/web/20220504134050id_/https://www.hofstede-insights.com/wp-json/v1/country)
  · [Publisher's score history](https://www.theculturefactor.com/frequently-asked-questions)
- **English-speaking ratio.** All 128 pinned population and speaker counts match the 4 June 2023 Wikipedia revision after
  name and formatting cleanup.
  The table cites sources from different years and includes undated estimates.
  [Wikipedia revision](https://en.wikipedia.org/w/index.php?title=List_of_countries_by_English-speaking_population&oldid=1158512569)
- **Daily sunshine.** The date of the full dataset is unknown.
  Station observation periods vary.
  Kabul uses 1956–1983 and Hong Kong uses 1981–2010.
  [Kabul station normals](https://data.un.org/Data.aspx?d=CLINO&f=ElementCode%3A15&q=sunshine) ·
  [Hong Kong station normals](https://www.hko.gov.hk/en/cis/normal/1981_2010/normals.htm)
- **Country coordinates.** All 244 pinned coordinate pairs match Google's table as archived in March 2011.
  [Archived Google table](https://web.archive.org/web/20110313110745id_/http://code.google.com:80/apis/publicdata/docs/canonical/countries_csv.html)
- **Continents.** All 202 pinned country and continent pairs appear in the 14 August 2023 Wikipedia revision after name
  normalization.
  [Wikipedia revision](https://simple.wikipedia.org/w/index.php?title=List_of_countries_by_continents&oldid=9002169)
- **Country codes.** The date of the pinned list is unknown.
  The list includes local additions such as `XKX` for Kosovo.
  [ISO country codes](https://www.iso.org/iso-3166-country-codes.html)
- **Natural Earth.** The publisher released the pinned version, 5.1.2, on 13 May 2022.
  [Release changelog](https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/CHANGELOG)

## Happy Planet Index 2019 data

Terra uses the 2019 rankings from the 2021 release.
All 152 country codes, ranks, and scores match the publisher's workbook to the precision of the CSV.
The workbook asks readers to cite Abdallah, Abrar and Marks (2021).
[2021 data workbook](https://happyplanetindex.org/wp-content/themes/hpi/public/downloads/happy-planet-index-2006-2020-public-data-set.xlsx)

The Wellbeing Economy Alliance invites readers to download the data for their own analyses.
The announcement and workbook give no explicit permission to republish the dataset.
The promotion pack covers communications materials.
[2021 release announcement](https://weall.org/the-latest-happy-planet-index-costa-rica-tops-the-list-beating-western-economies-on-sustainable-wellbeing/)
· [2021 promotion pack](https://docs.google.com/document/d/1dfzZIGAr3B2HA7IEu_zOhvwmmvt6PTZX88bsnE2395k/edit)

The old website terms restrict republication and redistribution of site material.
These terms predate the release.
Their scope for the workbook is unclear.
[Archived terms, section 4.5](https://web.archive.org/web/20211022121154id_/http://happyplanetindex.org/terms) ·
[Archived release page, 25 October 2021](https://web.archive.org/web/20211025203053id_/https://happyplanetindex.org/hpi/)
