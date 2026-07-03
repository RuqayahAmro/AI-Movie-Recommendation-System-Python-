import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import requests
from io import BytesIO
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

# ================= Configuration =================
DATASET_PATH = r"C:\Users\rokay\Downloads\netflix_titles.csv"

# API Configuration
USE_OMDB = False  
TMDB_API_KEY = "6ad9a6d3566dde2adf1c241c5d839044"
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"
OMDB_API_KEY = "6ad9a6d3566dde2adf1c241c5d839044"

# ================= Load and Prepare Data =================
print("[INFO] Loading Netflix dataset...")
try:
    df = pd.read_csv(DATASET_PATH)
    df = df.fillna("")
    
    df["combined_features"] = (
        df["description"] + " " +
        df["listed_in"] + " " +
        df["cast"] + " " +
        df["director"] + " " +
        df["type"]
    )
    
    print(f"[SUCCESS] Loaded {len(df)} movies/shows")
    
    print("[INFO] Building recommendation model...")
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2)
    )
    tfidf_matrix = tfidf.fit_transform(df["combined_features"])
    print("[SUCCESS] Model ready!")
    
    MODEL_LOADED = True
except FileNotFoundError:
    print(f"[ERROR] Dataset not found at: {DATASET_PATH}")
    MODEL_LOADED = False
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    MODEL_LOADED = False

# ================= Recommendation Function =================
def recommend_movies(movie_title, top_n=5):
    if movie_title not in df["title"].values:
        matches = df[df["title"].str.contains(movie_title, case=False, na=False)]
        if len(matches) == 0:
            return [f"'{movie_title}' not found in dataset"]
        else:
            movie_title = matches.iloc[0]["title"]
            print(f"[INFO] Using closest match: {movie_title}")
    
    idx = df.index[df["title"] == movie_title][0]
    similarity_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix)[0]
    similar_indices = np.argsort(similarity_scores)[::-1][1:top_n+1]
    recommendations = df["title"].iloc[similar_indices].tolist()
    
    return recommendations

# ================= UI Setup =================
root = tk.Tk()
root.title("🎬 Netflix Movie Recommendation System")
root.geometry("1000x650")
root.resizable(False, False)
root.configure(bg="#141414")

# ================= Background =================
try:
    bg_image = Image.open(r"C:\Users\rokay\Downloads\background.jpg")
    bg_image = bg_image.resize((1000, 650))
    bg_photo = ImageTk.PhotoImage(bg_image)
    bg_label = tk.Label(root, image=bg_photo)
    bg_label.place(x=0, y=0, relwidth=1, relheight=1)
except:
    bg_label = tk.Label(root, bg="#141414")
    bg_label.place(x=0, y=0, relwidth=1, relheight=1)
    bg_photo = None

# ================= Title =================
title_frame = tk.Frame(bg_label, bg="#E50914", bd=0)
title_frame.place(relx=0.5, y=60, anchor="center")

tk.Label(
    title_frame,
    text="🎬 NETFLIX",
    font=("Arial Black", 28, "bold"),
    fg="white",
    bg="#E50914",
    padx=30,
    pady=15
).pack()

subtitle_frame = tk.Frame(bg_label, bg="#000000", bd=0)
subtitle_frame.place(relx=0.5, y=120, anchor="center")

tk.Label(
    subtitle_frame,
    text="AI-Powered Movie Recommendation System",
    font=("Segoe UI", 14, "italic"),
    fg="#ffffff",
    bg="#000000",
    padx=25,
    pady=8
).pack()

status_frame = tk.Frame(bg_label, bg="#1a1a1a", bd=0)
status_frame.place(relx=0.5, y=165, anchor="center")

status_icon = "✓" if MODEL_LOADED else "✗"
status_color = "#00e676" if MODEL_LOADED else "#ff1744"
status_text = f"{status_icon} {len(df)} Movies & Shows Ready" if MODEL_LOADED else f"{status_icon} Model Not Loaded"

tk.Label(
    status_frame,
    text=status_text,
    font=("Segoe UI", 10, "bold"),
    fg=status_color,
    bg="#1a1a1a",
    padx=15,
    pady=5
).pack()

# ================= Entry =================
search_frame = tk.Frame(bg_label, bg="#2a2a2a", bd=0)
search_frame.place(relx=0.5, y=220, anchor="center")

tk.Label(
    search_frame,
    text="🔍",
    font=("Segoe UI", 16),
    fg="#999999",
    bg="#2a2a2a",
    padx=10
).pack(side="left")

movie_entry = tk.Entry(
    search_frame,
    font=("Segoe UI", 14),
    width=40,
    bg="#2a2a2a",
    fg="white",
    insertbackground="white",
    relief="flat",
    bd=0
)
movie_entry.pack(side="left", padx=(0, 10), pady=15)

def on_entry_click(event):
    if movie_entry.get() == 'Search for movies or TV shows...':
        movie_entry.delete(0, "end")
        movie_entry.config(fg='white')

def on_focusout(event):
    if movie_entry.get() == '':
        movie_entry.insert(0, 'Search for movies or TV shows...')
        movie_entry.config(fg='#999999')

movie_entry.insert(0, 'Search for movies or TV shows...')
movie_entry.config(fg='#999999')
movie_entry.bind('<FocusIn>', on_entry_click)
movie_entry.bind('<FocusOut>', on_focusout)

# ================= Button =================
btn = tk.Button(
    bg_label,
    text="🎬 GET RECOMMENDATIONS",
    font=("Segoe UI", 13, "bold"),
    bg="#E50914",
    fg="white",
    activebackground="#b8070f",
    activeforeground="white",
    relief="flat",
    bd=0,
    width=28,
    height=2,
    cursor="hand2"
)
btn.place(relx=0.5, y=285, anchor="center")

def on_enter(e):
    btn['background'] = '#b8070f'

def on_leave(e):
    btn['background'] = '#E50914'

btn.bind("<Enter>", on_enter)
btn.bind("<Leave>", on_leave)

# ================= Output Frame =================
output_frame = tk.Frame(bg_label, bg="#141414")
output_frame.place(relx=0.5, y=340, anchor="n", width=960, height=290)

poster_refs = []

# ================= Poster Functions =================
def fetch_poster(title):
    if not USE_OMDB and TMDB_API_KEY != "YOUR_TMDB_API_KEY_HERE":
        return fetch_poster_tmdb(title)
    return fetch_poster_omdb(title)

def fetch_poster_tmdb(title):
    try:
        clean_title = title.strip()
        search_url = f"{TMDB_BASE_URL}/search/multi"
        params = {'api_key': TMDB_API_KEY, 'query': clean_title, 'language': 'en-US'}
        
        response = requests.get(search_url, params=params, timeout=10)
        
        if response.status_code != 200:
            return create_placeholder_poster(title)
        
        data = response.json()
        
        if data.get('results') and len(data['results']) > 0:
            result = data['results'][0]
            poster_path = result.get('poster_path')
            
            if poster_path:
                poster_url = f"{TMDB_IMAGE_BASE_URL}{poster_path}"
                img_response = requests.get(poster_url, timeout=10)
                img = Image.open(BytesIO(img_response.content))
                img = img.resize((140, 210), Image.Resampling.LANCZOS)
                return ImageTk.PhotoImage(img)
        
        return create_placeholder_poster(title)
        
    except Exception as e:
        return create_placeholder_poster(title)

def fetch_poster_omdb(title):
    try:
        clean_title = title.strip()
        url = f"http://www.omdbapi.com/?t={clean_title}&apikey={OMDB_API_KEY}"
        response = requests.get(url, timeout=10)
        
        if response.status_code != 200:
            return create_placeholder_poster(title)
        
        data = response.json()
        
        if data.get('Response') == 'True' and data.get('Poster') and data['Poster'] != "N/A":
            poster_url = data['Poster']
            img_response = requests.get(poster_url, timeout=10)
            img = Image.open(BytesIO(img_response.content))
            img = img.resize((140, 210), Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(img)
        
        return create_placeholder_poster(title)
        
    except Exception as e:
        return create_placeholder_poster(title)

def create_placeholder_poster(title):
    from PIL import ImageDraw
    
    img = Image.new('RGB', (140, 210), color='#1a1a1a')
    draw = ImageDraw.Draw(img)
    
    for i in range(210):
        color_value = int(26 + (60 * i / 210))
        draw.rectangle([(0, i), (140, i+1)], fill=(color_value, color_value, color_value))
    
    draw.rectangle([(40, 80), (50, 130)], fill='#E50914')
    draw.rectangle([(90, 80), (100, 130)], fill='#E50914')
    points = [(50, 80), (90, 130), (90, 125), (55, 80)]
    draw.polygon(points, fill='#E50914')
    
    return ImageTk.PhotoImage(img)

# ================= Main Functions =================
def get_recommendations():
    if not MODEL_LOADED:
        messagebox.showerror("Error", "Model not loaded. Please check dataset path.")
        return
    
    movie = movie_entry.get().strip()
    if movie == "" or movie == "Search for movies or TV shows...":
        messagebox.showwarning("Warning", "Please enter a movie/show title")
        return
    
    recommendations = recommend_movies(movie, top_n=5)
    
    if len(recommendations) > 0 and "not found" in recommendations[0].lower():
        messagebox.showwarning("Not Found", recommendations[0])
        return
    
    display_recommendations(recommendations)

def display_recommendations(recommendations):
    for widget in output_frame.winfo_children():
        widget.destroy()
    poster_refs.clear()

    loading_label = tk.Label(
        output_frame,
        text="🎬 Finding perfect matches...",
        font=("Segoe UI", 14, "italic"),
        fg="#E50914",
        bg="#141414"
    )
    loading_label.pack(pady=100)
    root.update()

    loading_label.destroy()

    canvas = tk.Canvas(output_frame, bg="#141414", highlightthickness=0)
    scrollbar = tk.Scrollbar(output_frame, orient="horizontal", command=canvas.xview)
    scrollable_frame = tk.Frame(canvas, bg="#141414")

    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )

    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(xscrollcommand=scrollbar.set)

    for i, rec in enumerate(recommendations):
        frame = tk.Frame(
            scrollable_frame,
            bg="#1f1f1f",
            highlightbackground="#E50914",
            highlightthickness=1,
            relief="flat"
        )
        frame.pack(side="left", padx=15, pady=20)

        poster_container = tk.Frame(
            frame,
            bg="#000000",
            width=140,
            height=210,
            highlightbackground="#E50914",
            highlightthickness=2
        )
        poster_container.pack(pady=(10, 5))
        poster_container.pack_propagate(False)
        
        poster = fetch_poster(rec)
        lbl_img = tk.Label(poster_container, bg="#000000")
        lbl_img.pack(expand=True, fill="both")
        
        lbl_img.config(image=poster)
        lbl_img.image = poster
        poster_refs.append(poster)

        lbl_text = tk.Label(
            frame,
            text=rec,
            font=("Segoe UI", 12, "bold"),
            fg="white",
            bg="#1f1f1f",
            wraplength=150,
            justify="center"
        )
        lbl_text.pack(pady=(5, 10))
        
        info_label = tk.Label(
            frame,
            text="⭐ Recommended",
            font=("Segoe UI", 9),
            fg="#E50914",
            bg="#1f1f1f"
        )
        info_label.pack(pady=(0, 10))

    canvas.pack(side="top", fill="both", expand=True)
    scrollbar.pack(side="bottom", fill="x")

btn.config(command=get_recommendations)

print("[INFO] Starting GUI...")
if MODEL_LOADED:
    print("[SUCCESS] Ready to recommend movies!")
else:
    print("[WARNING] Model not loaded. Please check dataset path.")

root.mainloop()