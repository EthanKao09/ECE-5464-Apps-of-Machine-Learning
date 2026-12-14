# Import packages
import pandas as pd
from StatsReport import StatsReport

# Load the Excel file

file_path = r"D:\ECE5464\HW1\diabetic_data.csv"
df = pd.read_csv(file_path)

print(df.shape)

# Create Report
labels = df.columns
myreport = StatsReport()

# Create a simple data set summary for the console
for thisLabel in labels: # for each column, report stats
    thisCol = df[thisLabel]
    myreport.addCol(thisLabel, thisCol)
    print(myreport.to_string())

dirname = r"D:\ECE5464\HW1"
filename = "\DataQualityReport.xlsx"
myreport.writetofile(dirname + filename)