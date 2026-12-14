import pandas

class StatsReport:
    def __init__(self):
        self.statsdf = pandas.DataFrame()
        self.statsdf['stat'] = ['type', 'cardinality', 'mean', 'median', 'n_at_median', 'mode', 'n_at_mode', 'stddev', 'min', 'max', 'nrows', 'nzero', 'nques', 'nmissing']
    pass

    def addCol(self, label, d):
        if d.dtype in ['int64', 'float64']:

            mode_value = d.mode().iloc[0] if not d.mode().empty else None
            mode_count = d.value_counts().iloc[0] if not d.value_counts().empty else 0

            self.statsdf[label] = [
                d.dtype,
                d.nunique(),
                d.mean(),
                d.median(),
                (d == d.median()).sum(),
                mode_value,
                mode_count,
                d.std(),
                d.min(),
                d.max(),
                len(d),
                (d == 0).sum(),
                (d == '?').sum(),
                d.isna().sum()
            ]
        else:
            self.statsdf[label] = [
                d.dtype,
                d.nunique(),
                "N/A",
                "N/A",
                "N/A",
                d.mode().iloc[0] if not d.mode().empty else None,
                d.value_counts().iloc[0] if not d.value_counts().empty else 0,
                "N/A",
                "N/A",
                "N/A",
                len(d),
                (d == 0).sum(),
                (d == '?').sum(),
                d.isna().sum()
            ]

    def to_string(self):
        return self.statsdf.to_string()

    def writetofile(self, file_path):
        with pandas.ExcelWriter(file_path, engine='openpyxl') as writer:
            self.statsdf.to_excel(writer, index=False, sheet_name='StatsReport')