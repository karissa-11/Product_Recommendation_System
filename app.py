import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ======================
# PAGE CONFIG
# ======================

st.set_page_config(
    page_title="SmartCart AI",
    page_icon="🛍️",
    layout="wide"
)

# ======================
# LOAD DATA
# ======================

@st.cache_data
def load_data():

    df = pd.read_csv("flipkart_com-ecommerce_sample.csv")

    df = df[
        [
            "product_name",
            "description",
            "product_category_tree",
            "brand",
            "retail_price",
            "discounted_price"
        ]
    ]

    df["description"] = df["description"].fillna("")
    df["product_category_tree"] = df["product_category_tree"].fillna("")
    df["brand"] = df["brand"].fillna("Unknown")

    df = df.head(3000)

    df = df.drop_duplicates(subset="product_name")

    df["tags"] = (
        df["description"] +
        " " +
        df["product_category_tree"]
    )

    return df


df = load_data()

# ======================
# MODEL
# ======================

@st.cache_resource
def build_model(data):

    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=10000
    )

    tfidf_matrix = tfidf.fit_transform(data["tags"])

    similarity = cosine_similarity(tfidf_matrix)

    return similarity


similarity = build_model(df)

# ======================
# RECOMMEND FUNCTION
# ======================

def recommend(product_name):

    idx = df[df["product_name"] == product_name].index[0]

    distances = list(enumerate(similarity[idx]))

    distances = sorted(
        distances,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for i in distances[1:6]:

        product = df.iloc[i[0]].copy()

        product["score"] = round(i[1] * 100)

        recommendations.append(product)

    return recommendations


# ======================
# CUSTOM CSS
# ======================

st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#0F172A,#111827);
color:white;
}

.hero{
padding:35px;
border-radius:25px;
background: linear-gradient(135deg,#3B82F6,#8B5CF6);
text-align:center;
box-shadow:0px 10px 30px rgba(0,0,0,0.4);
margin-bottom:25px;
}

.hero h1{
font-size:42px;
font-weight:700;
color:white;
}

.hero p{
font-size:18px;
color:white;
}

.metric-card{
background:#1E293B;
padding:20px;
border-radius:20px;
text-align:center;
box-shadow:0px 5px 20px rgba(0,0,0,0.3);
}

.product-card{
background:#1E293B;
padding:20px;
border-radius:20px;
margin-bottom:20px;
border-left:5px solid #3B82F6;
}

</style>
""", unsafe_allow_html=True)

# ======================
# SIDEBAR
# ======================

with st.sidebar:

    st.title("🛍️ SmartCart AI")

    st.markdown("---")

    st.info(f"📦 Products : {len(df)}")

    st.success("🤖 AI Model : TF-IDF")

    st.warning("🎯 Similarity : Cosine")

    st.markdown("---")

    st.subheader("About Project")

    st.write("""
    Product Recommendation System using:

    ✔ TF-IDF Vectorization

    ✔ Cosine Similarity

    ✔ Machine Learning

    ✔ Content Based Filtering
    """)

# ======================
# HERO SECTION
# ======================

st.markdown("""
<div class='hero'>
<h1>🛍️ SmartCart AI Recommendation Engine</h1>
<p>
Personalized Product Suggestions Using Machine Learning
</p>
</div>
""", unsafe_allow_html=True)

# ======================
# KPI CARDS
# ======================
st.markdown("### 📊 Project Statistics")

s1,s2,s3,s4 = st.columns(4)

with s1:
    st.metric(
        "Products",
        len(df)
    )

with s2:
    st.metric(
        "Brands",
        df["brand"].nunique()
    )

with s3:
    st.metric(
        "Categories",
        df["product_category_tree"].nunique()
    )

with s4:
    st.metric(
        "Model",
        "TF-IDF"
    )

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class='metric-card'>
    <h3>📦 Products</h3>
    <h1>1765</h1>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class='metric-card'>
    <h3>🤖 Algorithm</h3>
    <h1>TF-IDF</h1>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class='metric-card'>
    <h3>🎯 Recommendation</h3>
    <h1>AI</h1>
    </div>
    """, unsafe_allow_html=True)

st.write("")
st.write("")

# ======================
# PRODUCT SELECTOR
# ======================
st.markdown("## 🔍 Find Similar Products")
st.write("Select any product and get AI-powered recommendations.")
selected_product = st.selectbox(
    "🔍 Search Product",
    df["product_name"]
)

# ======================
# BUTTON
# ======================

if st.button("🚀 Get Recommendations"):

    results = recommend(selected_product)

    st.markdown("## 🎯 Recommended Products")

    for item in results:

        retail = item["retail_price"]
        discount = item["discounted_price"]

        if pd.notna(retail) and pd.notna(discount):
            saving = retail - discount
        else:
            saving = 0

        st.markdown("---")

        col1, col2 = st.columns([4,1])

        with col1:

            st.subheader(item["product_name"])

            st.write(f"🏷️ Brand: {item['brand']}")

            st.write(
                f"📂 Category: {str(item['product_category_tree'])[:120]}"
            )

            st.write(f"💰 Retail Price: ₹{retail}")

            st.write(f"🔥 Discount Price: ₹{discount}")

            st.success(f"💸 You Save ₹{saving}")

        with col2:

            st.metric(
                "Match",
                f"{item['score']}%"
            )

            st.progress(
                min(int(item["score"]),100)
            )