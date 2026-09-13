# Monthly Mumbai dataset provenance

The source is Chavhan et al., *Epidemiological study to assess the impact of
COVID-19 pandemic on the occurrence of monsoon-related diseases in the city of
Mumbai* (Journal of Family Medicine and Primary Care, 2021), Figure 2a and
Table 1. The study used MCGM Epidemiological Cell data from all OPD and IPD
sources for January 2018–December 2020. The published annual malaria totals
are 5,036 (2018), 4,357 (2019), and 5,007 (2020).

The article does not provide a machine-readable monthly table. The 36 values
in the CSV were digitised from the malaria panel in Figure 2a. Pixel y-values
were mapped linearly to the panel's 0–1,500 scale, then each year's twelve
values were proportionally calibrated to the corresponding published annual
total. Rounded values therefore reproduce annual totals within one case.

This is a transparent reconstruction, not raw MCGM data. It is suitable for a
reproducible modelling demonstration and exploratory fitting, but any
publication claiming precise parameter estimates should replace it with the
underlying Epidemiology Cell/HMIS extract.

