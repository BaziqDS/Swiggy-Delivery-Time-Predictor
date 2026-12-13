from dataclasses import dataclass


@dataclass(frozen=True)
class Restaurant:
    id: str
    name: str
    area: str
    cuisine: str
    city_code: str
    city_label: str
    default_city_type: str
    lat: float
    lon: float


# City codes match the exact 22 cities learned by the model from swiggy.csv
CITIES: dict[str, str] = {
    "MUM": "Mumbai",
    "BANG": "Bengaluru",
    "HYD": "Hyderabad",
    "PUNE": "Pune",
    "CHEN": "Chennai",
    "JAP": "Jaipur",
    "INDO": "Indore",
    "KOL": "Kolkata",
    "GOA": "Goa",
    "SUR": "Surat",
    "COIMB": "Coimbatore",
    "MYS": "Mysuru",
    "RANCHI": "Ranchi",
    "VAD": "Vadodara",
    "KOC": "Kochi",
    "LUDH": "Ludhiana",
    "KNP": "Kanpur",
    "ALH": "Prayagraj (Allahabad)",
    "AURG": "Aurangabad",
    "AGR": "Agra",
    "DEH": "Dehradun",
    "BHP": "Bhopal",
}


# Coordinates are sampled directly from valid restaurant locations in data/raw/swiggy.csv
RESTAURANTS: list[Restaurant] = [
    # Mumbai
    Restaurant("MUM_1", "Bademiya Kitchen", "Andheri West", "Mughlai, Kebabs", "MUM", "Mumbai", "metropolitian", 19.12200, 72.83472),
    Restaurant("MUM_2", "Spice Route Bistro", "Malad West", "North Indian, Chinese", "MUM", "Mumbai", "metropolitian", 19.17627, 72.83672),
    Restaurant("MUM_3", "Powai Tandoor House", "Powai", "Tandoor, Biryani", "MUM", "Mumbai", "metropolitian", 19.12200, 72.90849),
    Restaurant("MUM_4", "Juhu Coastal Cafe", "Juhu", "Coastal, Seafood", "MUM", "Mumbai", "urban", 19.09146, 72.82781),
    # Bengaluru
    Restaurant("BANG_1", "Indiranagar Spice Bowl", "Indiranagar", "South Indian, Thali", "BANG", "Bengaluru", "metropolitian", 12.97022, 77.64049),
    Restaurant("BANG_2", "Koramangala Wok & Grill", "Koramangala", "Asian, Bowls", "BANG", "Bengaluru", "metropolitian", 12.93418, 77.61580),
    Restaurant("BANG_3", "MG Road Cafe Roasters", "Central Bengaluru", "Cafe, Continental", "BANG", "Bengaluru", "urban", 12.97253, 77.60818),
    Restaurant("BANG_4", "Sarjapur Curry Express", "Bellandur", "Biryani, North Indian", "BANG", "Bengaluru", "metropolitian", 12.91304, 77.68324),
    # Hyderabad
    Restaurant("HYD_1", "Jubilee Nizami Biryani", "Jubilee Hills", "Hyderabadi, Biryani", "HYD", "Hyderabad", "metropolitian", 17.43167, 78.40832),
    Restaurant("HYD_2", "Madhapur Tiffin House", "Madhapur", "South Indian, Snacks", "HYD", "Hyderabad", "metropolitian", 17.43381, 78.38674),
    Restaurant("HYD_3", "Hitech City Grill Co.", "Hitech City", "Wraps, Burgers", "HYD", "Hyderabad", "urban", 17.45198, 78.38588),
    # Pune
    Restaurant("PUNE_1", "Viman Nagar Dhaba", "Viman Nagar", "North Indian, Tandoor", "PUNE", "Pune", "metropolitian", 18.56245, 73.91662),
    Restaurant("PUNE_2", "Shivajinagar Spice Co.", "Shivajinagar", "Maharashtrian, Thali", "PUNE", "Pune", "urban", 18.54626, 73.84253),
    Restaurant("PUNE_3", "Wakad Street Kitchen", "Wakad", "Street Food, Fast Food", "PUNE", "Pune", "metropolitian", 18.59272, 73.77357),
    # Chennai
    Restaurant("CHEN_1", "T. Nagar Filter Coffee & Tiffins", "T. Nagar", "South Indian, Breakfast", "CHEN", "Chennai", "metropolitian", 13.04469, 80.24244),
    Restaurant("CHEN_2", "Adyar Chettinad Kitchen", "Adyar", "Chettinad, Biryani", "CHEN", "Chennai", "metropolitian", 13.00580, 80.25074),
    Restaurant("CHEN_3", "Velachery Bowl Factory", "Velachery", "Indo-Chinese, Bowls", "CHEN", "Chennai", "urban", 12.98605, 80.21811),
    # Jaipur
    Restaurant("JAP_1", "Pink City Haveli Kitchen", "Malviya Nagar", "Rajasthani, Thali", "JAP", "Jaipur", "metropolitian", 26.84960, 75.80051),
    Restaurant("JAP_2", "C-Scheme Royal Tandoor", "C-Scheme", "North Indian, Kebabs", "JAP", "Jaipur", "urban", 26.90519, 75.79459),
    Restaurant("JAP_3", "Vaishali Spice Junction", "Vaishali Nagar", "Street Food, Chaat", "JAP", "Jaipur", "metropolitian", 26.91399, 75.75289),
    # Indore
    Restaurant("INDO_1", "Vijay Nagar Poha & Bites", "Vijay Nagar", "Indori, Snacks", "INDO", "Indore", "metropolitian", 22.74505, 75.89247),
    Restaurant("INDO_2", "Palasia Royal Kitchen", "Palasia", "North Indian, Meals", "INDO", "Indore", "urban", 22.72702, 75.88417),
    # Kolkata
    Restaurant("KOL_1", "Park Street Roll & Biryani", "Park Street", "Bengali, Mughlai", "KOL", "Kolkata", "metropolitian", 22.55267, 88.35289),
    Restaurant("KOL_2", "Ballygunge Heritage Cafe", "Ballygunge", "Bengali, Continental", "KOL", "Kolkata", "metropolitian", 22.53913, 88.36551),
    Restaurant("KOL_3", "Salt Lake Wok Express", "Salt Lake", "Chinese, Momos", "KOL", "Kolkata", "urban", 22.56936, 88.43345),
    # Goa
    Restaurant("GOA_1", "Calangute Shack Kitchen", "Calangute", "Goan, Seafood", "GOA", "Goa", "urban", 15.54442, 73.76667),
    Restaurant("GOA_2", "Candolim Coastal Grill", "Candolim", "Continental, Grill", "GOA", "Goa", "semi-urban", 15.51315, 73.78346),
    # Surat
    Restaurant("SUR_1", "Piplod Farsan & Meals", "Piplod", "Gujarati, Thali", "SUR", "Surat", "metropolitian", 21.16052, 72.77148),
    Restaurant("SUR_2", "Citylight Cafe & Waffles", "Citylight", "Cafe, Desserts", "SUR", "Surat", "urban", 21.17334, 72.79273),
    # Coimbatore
    Restaurant("COIMB_1", "Race Course Kongu Kitchen", "Race Course", "South Indian, Meals", "COIMB", "Coimbatore", "metropolitian", 11.00367, 76.97649),
    Restaurant("COIMB_2", "Peelamedu Grill House", "Peelamedu", "Biryani, Tandoor", "COIMB", "Coimbatore", "urban", 11.02248, 76.99567),
    # Mysuru
    Restaurant("MYS_1", "Gokulam Dosa Palace", "Gokulam", "South Indian, Cafe", "MYS", "Mysuru", "urban", 12.32319, 76.62796),
    Restaurant("MYS_2", "Palace Road Spice Kitchen", "Central Mysuru", "Biryani, North Indian", "MYS", "Mysuru", "metropolitian", 12.31107, 76.65488),
    # Ranchi
    Restaurant("RANCHI_1", "Lalpur Tandoor & Curry", "Lalpur", "North Indian, Chinese", "RANCHI", "Ranchi", "urban", 23.36975, 85.33982),
    Restaurant("RANCHI_2", "Main Road Biryani Hub", "Central Ranchi", "Biryani, Kebabs", "RANCHI", "Ranchi", "metropolitian", 23.35780, 85.32515),
    # Vadodara
    Restaurant("VAD_1", "Alkapuri Kathiyawadi Kitchen", "Alkapuri", "Gujarati, Thali", "VAD", "Vadodara", "metropolitian", 22.31136, 73.16480),
    Restaurant("VAD_2", "Sayajigunj Fast Bites", "Sayajigunj", "Fast Food, Beverages", "VAD", "Vadodara", "urban", 22.31024, 73.15892),
    # Kochi
    Restaurant("KOC_1", "Edappally Malabar Kitchen", "Edappally", "Kerala, Seafood", "KOC", "Kochi", "metropolitian", 10.02068, 76.31063),
    Restaurant("KOC_2", "MG Road Coastal Bistro", "Ernakulam", "South Indian, Biryani", "KOC", "Kochi", "urban", 9.98570, 76.29678),
    # Ludhiana
    Restaurant("LUDH_1", "Sarabha Nagar Butter Kitchen", "Sarabha Nagar", "Punjabi, Tandoor", "LUDH", "Ludhiana", "metropolitian", 30.89958, 75.80935),
    Restaurant("LUDH_2", "Model Town Grill & Naan", "Model Town", "North Indian, Kebabs", "LUDH", "Ludhiana", "urban", 30.89286, 75.82220),
    # Kanpur
    Restaurant("KNP_1", "Swaroop Nagar Spice Table", "Swaroop Nagar", "Awadhi, North Indian", "KNP", "Kanpur", "metropolitian", 26.47911, 80.31504),
    Restaurant("KNP_2", "Civil Lines Chaat & Meals", "Civil Lines", "Street Food, Meals", "KNP", "Kanpur", "urban", 26.46350, 80.37293),
    # Prayagraj (Allahabad)
    Restaurant("ALH_1", "Civil Lines Heritage Dhaba", "Civil Lines", "North Indian, Thali", "ALH", "Prayagraj (Allahabad)", "urban", 25.44966, 81.83974),
    Restaurant("ALH_2", "Sangam Cafe & Snacks", "Georgetown", "Snacks, Beverages", "ALH", "Prayagraj (Allahabad)", "metropolitian", 25.45769, 81.83558),
    # Aurangabad
    Restaurant("AURG_1", "CIDCO Spice Kitchen", "CIDCO", "Maharashtrian, Biryani", "AURG", "Aurangabad", "urban", 19.87643, 75.36479),
    Restaurant("AURG_2", "Kranti Chowk Tandoor", "Kranti Chowk", "North Indian, Chinese", "AURG", "Aurangabad", "metropolitian", 19.87502, 75.32241),
    # Agra
    Restaurant("AGR_1", "Tajganj Mughlai Darbar", "Tajganj", "Mughlai, Kebabs", "AGR", "Agra", "metropolitian", 27.16330, 78.05704),
    Restaurant("AGR_2", "Sadar Bazaar Street Bites", "Sadar Bazaar", "North Indian, Snacks", "AGR", "Agra", "urban", 27.16511, 78.01505),
    # Dehradun
    Restaurant("DEH_1", "Rajpur Road Valley Cafe", "Rajpur Road", "Cafe, Tibetan", "DEH", "Dehradun", "urban", 30.37220, 78.07715),
    Restaurant("DEH_2", "Clock Tower Spice Kitchen", "Central Dehradun", "North Indian, Momos", "DEH", "Dehradun", "metropolitian", 30.32797, 78.04611),
    # Bhopal
    Restaurant("BHP_1", "MP Nagar Bhopali Zaika", "MP Nagar", "Mughlai, North Indian", "BHP", "Bhopal", "metropolitian", 23.23425, 77.43401),
    Restaurant("BHP_2", "Arera Colony Lakeview Cafe", "Arera Colony", "Continental, Fast Food", "BHP", "Bhopal", "urban", 23.21429, 77.43536),
]


def get_restaurants_by_city(city_code: str) -> list[Restaurant]:
    return [r for r in RESTAURANTS if r.city_code == city_code]
