# ====================================
# Εισαγωγή των απαραίτητων βιβλιοθηκών
import eurostat
import airportsdata
import unicodedata
import math
import pandas as pd

# ===================
# Ορισμοί συναρτήσεων

# Υπολογισμός της απόστασης μεταξύ δύο σημείων έχοντας τις συντεταγμένες τους (Για λόγους απλότητας δεν λαμβάνουμε
# υπόψη την πραγματική απόσταση που θα διένυε ένα αεροπλάνο καθώς στην πραγματικότητα ακολουθούνται συγκεκριμένοι
# αεροδιάδρομοι και το μονοπάτι δεν είναι πραγματική ευθεία). Η συνάρτηση δέχεται το όνομα 
# δύο αεροδρομίων και επιστρέφει την απ όσταση μεταξύ τους σε χιλιόμετρα, όπως περιγράφηκε παραπάνω.
def calcAirportDistance(loc1, loc2):
    if loc1 not in airportLocations or loc2 not in airportLocations:
        return None
    lat1, long1 = map(math.radians, airportLocations[loc1])
    lat2, long2 = map(math.radians, airportLocations[loc2])
    dlat, dlong = lat2 - lat1, long2 - long1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlong / 2) ** 2 
    return  6371 * 2 * math.asin(math.sqrt(a))

# Μία συνάρτηση που απλά εκτυπώνει ένα διαχωριστικό. Χρησημεύει στο readability των output.
def printSpacer():
    print("=========================================================================================")
    
# ===============
# Βασικός κώδικας

# Λήψη του dataset σε μορφή dataframe μέσω του API της Eurostat
datasetDf = eurostat.get_data_df("avia_par_de", filter_pars = {"freq": "M", "unit": "PAS", "tra_meas": ["PAS_CRD_DEP", "PAS_CRD_ARR"], "startPeriod": "2018-01"})

# Καθαρισμός του ονόματος ενός column
datasetDf.columns = [col.split("\\")[0] for col in datasetDf.columns]

# Αφαίρεση columns χωρίς ουσιώδη δεδομένα
datasetDf.drop(columns = ["freq", "unit"], inplace=True)

# Αλλαγή της μορφοποίησης του dataset ώστε κάθε μήνας να είναι σε ξεχωριστή πλειάδα. Αυτό κάνει ευκολότερη 
# την εφαρμογή αλγορίθμων εξόρυξης δεδομένων στα επόμενα στάδια της εργασίας
idColumns = ["airp_pr", "tra_meas"]
monthColumns = [column for column in datasetDf.columns if column not in idColumns]

datasetDf = datasetDf.melt(
    id_vars=idColumns,
    value_vars=monthColumns,
    var_name="Month",
    value_name="Passengers",
)

# Μετατροπή του πεδίου Passengers απο float σε integer για τα values που δεν είναι κενά
datasetDf["Passengers"] = pd.to_numeric(
    datasetDf["Passengers"],
    errors="coerce"
)

# Διαίρεση του ενοποιημένου πεδίου airp_pr το οποίο περιέχει το αεροδρόμιο προέλευσης και προορισμού (π.χ. DE_EDDB_EL_LGAV -> DE | EDDB | EL | LGAV)
parts = datasetDf["airp_pr"].str.split("_",  expand=True)
originAirport = parts[1]
destAirport = parts[3]

# Το isDomestic και οι ακόλουθες πράξεις στο dataset χρησιμοποιείται προκειμένου να διασφαλίστει ότι τα δρομολόγια εσωτερικού
# θα συνενωθούν σωστά στο dataset αποτελέσματος 
isDomestic = parts[0] == parts[2]
datasetDf["Origin"] = originAirport.where(~isDomestic, originAirport.where(originAirport <= destAirport, destAirport))
datasetDf["Destination"] = destAirport.where(~isDomestic, destAirport.where(originAirport <= destAirport, originAirport))

# Συνένωση του Origin -> Destination με το Destination -> Origin σε μία πλειάδα του dataset για λόγους βελτιστοποίησης του
# readability και διευκόλυνσης της επεξεργασίας στα επόμενα βήματα της εργασίας
isAtoB = ((datasetDf["tra_meas"] == "PAS_CRD_DEP") & (originAirport == datasetDf["Origin"])) | ((datasetDf["tra_meas"] == "PAS_CRD_ARR") & (originAirport != datasetDf["Origin"]))
datasetDf["Origin_To_Destination_Passengers"] = datasetDf["Passengers"].where(isAtoB)
datasetDf["Destination_To_Origin_Passengers"] = datasetDf["Passengers"].where(~isAtoB)

# Δημιουργία πινάκων αντιστοίχησης κωδικού αεροδρομίου με το όνομά του και την τοποθεσία του
airports = airportsdata.load("ICAO")
airportInfo = {}
airportLocations = {}
for code, info in airports.items():
    # Οι αντικαταστάσεις των κομμάτων, των αποστρόφων καθώς και γίνονται για λόγους διασφάλισης ότι δεν θα υπάρξει
    # πρόβλημα κατα το διάβασμα του dataset απο το Weka
    airportInfo[code] = unicodedata.normalize("NFKD", info["name"]).encode("ascii", "ignore").decode("ascii").replace("'", "").replace(",", "").strip()
    airportLocations[code] = (info["lat"], info["lon"])

# Υπολογισμός της χιλιομετρικής απόστασης των μοναδικών διαδρομών σε έναν πίνακα αντιστοίχησης
uniqueRoutes = datasetDf[["Origin", "Destination"]].drop_duplicates()
uniqueRoutes["Distance"] = [
    calcAirportDistance(origin, destination)
    for origin, destination in zip(uniqueRoutes["Origin"], uniqueRoutes["Destination"])
]
uniqueRoutes["Distance"] = uniqueRoutes["Distance"].astype(float).round(2)
datasetDf = datasetDf.merge(uniqueRoutes, on=["Origin", "Destination"], how="left")
uniqueRoutes["Origin"] = uniqueRoutes["Origin"].map(airportInfo).fillna(uniqueRoutes["Origin"])
uniqueRoutes["Destination"] = uniqueRoutes["Destination"].map(airportInfo).fillna(uniqueRoutes["Destination"])

# Αποθήκευση του πίνακα αντιστοίχησης διαδρομών με τις αποστάσεις τους για χρήση απο άλλους κώδικες της εργασίας μας
uniqueRoutes.to_csv("distance_table.csv", index=False, encoding="utf-8")

# Μετατροπή των κωδικών αεροδρομίων (π.χ. EDDB, LGAV) στα ονόματά τους ώστε να είναι ευκολότερο
# και readable το visualisation στα διαγράμματα χρησιμοποιώντας τον πίνακα αντιστοίχησης
datasetDf["Origin"] = datasetDf["Origin"].map(airportInfo).fillna(datasetDf["Origin"])
datasetDf["Destination"] = datasetDf["Destination"].map(airportInfo).fillna(datasetDf["Destination"])

# Προσθήκη των στηλών Month και Year (ουσιαστικά διαιρούμε το αρχικό πεδίο Month που είχε τιμές τύπου "2018-05" σε δύο ξεχωριστές στήλες)
datasetDf["Year"] = datasetDf["Month"].str.slice(0, 4).astype(int)
datasetDf["Month"] = datasetDf["Month"].str.slice(5, 7).astype(int)

# Αφαίρεση των πεδίων "tra_meas" και "airp_pr" καθώς δεν μας χρειάζονται στο τελικό dataset (δίνουμε στο dataset την τελική του μορφή), και ταξινόμηση του dataset ανα δρομολόγιο και μήνα
datasetDf = (
    datasetDf.groupby(["Origin", "Destination", "Year", "Month", "Distance"], as_index=False, dropna=False)[["Origin_To_Destination_Passengers", "Destination_To_Origin_Passengers"]].mean().sort_values(["Origin", "Destination", "Year", "Month"]).reset_index(drop=True)
)

# Υπολογισμός του συνολικού αριθμού επιβατών για κάθε δρομολόγιο
datasetDf["Total_Passengers"] = datasetDf[["Origin_To_Destination_Passengers", "Destination_To_Origin_Passengers"]].sum(axis=1, min_count=1)

# Αποθήκευση του μετασχηματισμένου αρχικού dataset
datasetDf.to_csv("avia_par_de_filtered.csv", index=False, encoding="utf-8")

# Εκτύπωση μυνήματος επιτυχούς εκτέλεσης
printSpacer()
print("Successfull creation of avia_par_de_filtered.csv & distance_table.csv")
printSpacer()