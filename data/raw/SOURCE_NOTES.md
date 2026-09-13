# Data provenance and transcription decisions

The CSV combines two published tables:

1. 2012–2021: Praja Foundation, *State of Health in Mumbai 2022*,
   Table 18, page 27 of the report.
2. 2022–2023: Praja Foundation, *State of Health in Mumbai 2024*,
   Table 29, page 41 of the report.

The overlapping 2014–2021 values were checked between the two reports. Ward
labels are the 24 BMC administrative wards. Values are integer registrations
reported by BMC dispensaries.

Important limitations:

- The data are facility registrations, not population infection incidence.
- The ward may reflect the reporting unit rather than place of infection.
- Private facilities and other government facility classes are not represented
  in the ward table.
- Clinic availability and reporting practice changed over time.
- A ward has a published value of 2,382 in 2022. This is an extreme discontinuity
  and could be a genuine outbreak, redistribution of reporting, or data error.
  It is not corrected without primary-source evidence.
- Population denominators are not included because the reports' displayed
  average-per-capita column does not provide a consistent ward-year population
  series. The analysis concerns counts within one reporting system, not incidence.

The project's immutable raw data are transcribed rather than scraped so the
analysis remains reproducible even if publisher URLs change. Any correction
must be documented here and committed as a distinct data revision.

