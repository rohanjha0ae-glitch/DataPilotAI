import pandas as pd

def profile_dataset(df: pd.DataFrame) -> dict:
    """Generate a basic dataquality"""
    totalrows, totalcolumns = df.shape
    missing = df.isnull().sum()
    duplicaterows = int(df.duplicated().sum())
    
    columnreport = []
    
    for column in df.columns:
        series = df[column]
        
        columnreport.append({
            "column": str(column),
            "dtype": str(series.dtype),
            "missingcount": int(series.isnull().sum ()),
            "missingpercent": round(
                float(series.isnull().mean() * 100),2
            ) if totalrows else 0.0,
            "uniquecount": int(series.nunique()),
        })
    return {
        "totalrows": totalrows,
        "totalcolumns": totalcolumns,
        "duplicaterows": duplicaterows,
        "totalmissingcells": int(missing.sum()),
        "columns": columnreport,
    }     
        
    