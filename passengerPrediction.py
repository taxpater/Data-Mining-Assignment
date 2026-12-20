# ====================================
# Εισαγωγή των απαραίτητων βιβλιοθηκών
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===================
# Ορισμοί συναρτήσεων

# Μία συνάρτηση που απλά εκτυπώνει ένα διαχωριστικό. Χρησημεύει στο readability των output.
def printSpacer():
    print("=========================================================================================")
    
# ===============
# Βασικός κώδικας
# Διάβασμα του dataset μας
datasetDf = pd.read_csv("avia_par_de_filtered.csv")

# Μετατροπή των αριθμητικών στηλών σε αριθμητικούς τύπους δεδομένων
datasetDf["Year"] = pd.to_numeric(datasetDf["Year"], errors="coerce")
datasetDf["Month"] = pd.to_numeric(datasetDf["Month"], errors="coerce")
datasetDf["Total_Passengers"] = pd.to_numeric(datasetDf["Total_Passengers"], errors="coerce")

# Αφαίρεση των γραμμών με ελλειπή features καθώς δεν συνεισφέρουν θεττικά στο regression
datasetDf = datasetDf.dropna(subset=["Origin", "Destination", "Year", "Month", "Total_Passengers"]).copy()

# Διόρθωση των τύπων δεδομένων για το Year και το Month
datasetDf["Year"] = datasetDf["Year"].astype(int)
datasetDf["Month"] = datasetDf["Month"].astype(int)

# Οι μήνες δίνονται σε εύρος 1 - 12, το οποίο απο μόνο του δεν επιτρέπει στο μοντέλο να κατανοήσει ότι ο Ιανουάριος (1ος μήνας)
# είναι επόμενος του Δεκεμβρίου (12ος μήνας). Αυτό είναι πολύ σημαντικό να ληφθεί υπ' όψιν απο το μοντέλο καθώς αυτοί οι δυο σχετίζονται
# άμεσα καθώς μαζί εκφράζουν την αύξηση της επιβατικής κίνησης λόγω Χριστουγέννων. Προκειμένου το μοντέλο μας να μπορεί να κατανοήσει το
# proximity μεταξύ του Δεκεμβρίου και του Ιανουαρίου κάνουμε μία "κανονικοποίηση" με ημίτονα και συνημίτονα.
datasetDf["Month_sin"] = np.sin(2 * np.pi * datasetDf["Month"] / 12)
datasetDf["Month_cos"] = np.cos(2 * np.pi * datasetDf["Month"] / 12)

# Όπως προαναφέρθηκε στην αναφορά, πρέπει να αφαιρέσουμε τα έτη 2020 και 2021 καθώς περιέχουν irregular data λόγω του ότι αποτελούν τα
# έτη της κορύφωσης της πανδημίας, με αποτέλεσμα η επιβατική κίνηση να είναι μειωμένη και να μην είναι αντιπροσωπευτική.
trainingSet = datasetDf[(~datasetDf["Year"].isin([2020, 2021]))].copy()

results = []
yActual = []
yPredicted = []

# Για κάθε δρομολόγιο, εκπαιδεύουμε ένα ξεχωριστό regression model ώστε να αυξήσουμε την ακρίβεια των προβλέψεων
# αφού κάθε δρομολόγιο έχει διαφορετική εποχικότητα και τάσεις κάθε μήνα
for (origin, destination), routeData in trainingSet.groupby(["Origin", "Destination"]):
    # Διαιρούμε το dataset για κάθε δρομολόγιο σε testing το οποίο περιέχει όλα τα observations του 2024
    # και training το οποίο περιέχει όλα τα υπόλοιπα
    evaluationTrain = routeData[routeData["Year"] < 2024]
    evaluationTest = routeData[routeData["Year"] == 2024]
    
    # Σε αυτό το κομμάτι, εκπαιδεύουμε ένα μοντέλο καθαρά για σκοπούς evaluation της παλινδρόμησης, χρησιμοποιώντας
    # την παραπάνω διαίρεση του σετ δεδομένων σε testing και training, ώστε να 
    if len(evaluationTrain) > 0 and len(evaluationTest) > 0:
        xTrain = evaluationTrain[["Year", "Month_sin", "Month_cos"]]
        yTrain = evaluationTrain["Total_Passengers"]
        xTest = evaluationTest[["Year", "Month_sin", "Month_cos"]]
        yTest = evaluationTest["Total_Passengers"]
        
        model = LinearRegression()
        model.fit(xTrain, yTrain)
        predictions = np.maximum(model.predict(xTest), 0).round().astype(int)
        
        yActual.extend(yTest.tolist())
        yPredicted.extend(predictions.tolist())
    
    # Εδώ εκπαιδεύουμε ξανά το μοντέλο χρησιμοποιώντας όλα τα διαθέσιμα δεδομένα (και του 2024),
    # καθώς εδώ ο στόχος μας είναι η όσο το δυνατόν μεγαλύτερη ακρίβεια των προβλέψεών μας
    xTrain = routeData[["Year", "Month_sin", "Month_cos"]]
    yTrain = routeData["Total_Passengers"]
    model = LinearRegression()
    model.fit(xTrain, yTrain)
    
    # Δημιουργία ενός dataframe με τα έτη 2025, 2026, καθώς και τους μήνες τους, ώστε να προβλέψουμε την μελλοντική ζήτηση αυτών
    futureData = pd.DataFrame({
        "Year": np.repeat([2025, 2026], 12),
        "Month": list(range(1, 13))* 2
    })
    
    # Εφαρμογή της κυκλικής κωδικοποίησης για τους ίδιους λόγους με παραπάνω
    futureData["Month_sin"] = np.sin(2 * np.pi * futureData["Month"] / 12)
    futureData["Month_cos"] = np.cos(2 * np.pi * futureData["Month"] / 12)
    
    # Πρόβλεψη των μελλοντικών τιμών για αυτή την διαδρομή
    xFuture = futureData[["Year", "Month_sin", "Month_cos"]]
    predictions = model.predict(xFuture)
    
    # Με την επόμενη γραμμή κώδικα διασφαλίζουμε ότι εάν υπάρξουν αρνητικές προβλέψεις
    # απο το LinearRegression, αυτές θα αντικατασταθούν με μηδενικά, καθώς δεν γίνεται η
    # επιβατική κίνηση να είναι αρνητική. Επίσης, στρογγυλοποιούμε την προβλεπόμενη τιμή
    # γιατί δεν νοείται δεκαδικός αριθμός επιβατών και μετατρέπουμε την στήλη σε ακέραιο 
    # τύπο δεδομένων
    predictions = np.maximum(predictions, 0).round().astype(int)
    
    # Reformat και προσθήκη των νέων μελλοντικών δεδομένων στον πίνακα αποτελεσμάτων μας
    futureData["Origin"] = origin
    futureData["Destination"] = destination
    futureData["Total_Passengers"] = predictions
    results.append(futureData)

# Υπολογισμός και εκτύπωση των μετρικών του regression
printSpacer()
print("Regression Evaluation:")
mae = mean_absolute_error(yActual, yPredicted)
mse = mean_squared_error(yActual, yPredicted)
rmse = np.sqrt(mse)
r2 = r2_score(yActual, yPredicted)

print(f"""Mean Absolute Error: {mae}
Mean Squared Error: {mse}
Root Mean Squared Error: {rmse}
R2 Score: {r2}""")
printSpacer()

# Συνένωση των αποτελεσμάτων σε ένα dataframe
results = pd.concat(results, ignore_index=True)

# Μορφοποίηση των αποτελεσμάτων ώστε να μοιάζουν με το original dataset προκειμένου να τα κάνουμε join στο επόμενο βήμα της εργασίας
results = results[[
    "Origin",
    "Destination",
    "Year",
    "Month",
    "Total_Passengers"
]].sort_values(by=["Origin", "Destination", "Year", "Month"]).reset_index(drop=True)

# Προσθήκη και των αποστάσεων στα αποτελέσματα ώστε να είναι ίδιο με το αρχικό dataset
distanceTable = pd.read_csv("distance_table.csv")
results = results.merge(distanceTable, on=["Origin", "Destination"], how = "left")

# Αποθήκευση του αποτελέσματος σε csv
results.to_csv("avia_par_de_regression_predictions_2025_2026.csv", index=False, encoding="utf-8")

# Δημιουργία ενός απλού plot που συγκρίνει τις προβλέψεις του μοντέλου με τα πραγματικά δεδομένα
plt.figure(figsize=(10,6))
plt.title("Real Vs. Predicted passenger traffic")
plt.xlabel("Amount of observations")
plt.ylabel("Amount of passengers")
plt.plot(yActual, label="Real passenger numbers", marker="o")
plt.plot(yPredicted, label="Predicted passenger numbers", marker="x")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Εκτύπωση μυνήματος επιτυχούς εκτέλεσης
print("Successful run of Linear Regression. Results saved successfully on avia_par_de_regression_predictions_2025_2026.csv.")
printSpacer()