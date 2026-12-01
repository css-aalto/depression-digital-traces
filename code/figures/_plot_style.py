"""
Figure style: sizes, fonts, colours, labels.

Input:  none (imported by the figure scripts)
Output: none
"""

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42          
matplotlib.rcParams["ps.fonttype"] = 42           
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

CM = 1 / 2.54
BASE_PT = 7                       
SINGLE_COLUMN_CM = (8.7, 10.0)    
DOUBLE_COLUMN_CM = (17.8, 9.0)

SIG_COLOR = "#1f5fb0"             
NS_COLOR = "#8f8f88"              
ZERO_LINE_COLOR = "#b8b7ac"
BAND_COLOR = "#f8f4ec"            
XLIM_G = (-0.55, 0.75)         

DEVICE_TITLES = {"mobile": "Mobile", "desktop": "Desktop"}

# feature labels
LABELS = {
    "cat_social_media_daily_active_hr": "Social media",
    "cat_messaging_daily_active_hr": "Messaging",
    "cat_entertainment_daily_active_hr": "Entertainment",
    "cat_news_daily_active_hr": "News",
    "cat_shopping_daily_active_hr": "Shopping",
    "cat_games_daily_active_hr": "Gaming",
    "cat_adult_daily_active_hr": "Adult content",
    "cat_work_related_daily_active_hr": "Productivity",
    "avg_session_duration_hr": "Session duration",
    "avg_daily_num_sessions": "Daily sessions",
    "avg_time_between_sessions_hr": "Inter-session gap",
    "night_ratio": "Nighttime ratio",
    "interdaily_stability": "Interdaily stability",
}
