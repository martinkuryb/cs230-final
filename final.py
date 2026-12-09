"""
Name:        Martin Kury
CS230:       Section 6
Data:        Airbnb Listings and Reviews, Cambridge, MA (September 2026)
             airbnb_camb_listings.csv and airbnb_camb_reviews.csv
Source:      Inside Airbnb, https://insideairbnb.com/get-the-data/ (CC BY 4.0)
URL:         https://cs230-final-mk.streamlit.app/

Description: This program analyzes Airbnb listings and reviews in
Cambridge, Massachusetts, to help visitors make informed decisions
about their accommodations. Users can compare median nightly prices,
find the most-reviewed listings based on their preferences, and
identify the months with the highest and lowest review activity.
The program uses interactive filters, charts, maps, and tables to
display and analyze the data.

LLM used:    Claude (Anthropic)

References:  Inside Airbnb data assumptions, https://insideairbnb.com/data-assumptions/
             Streamlit documentation, https://docs.streamlit.io/
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import pydeck as pdk
import streamlit as st
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

#[DEPLOY] IDENTIFY & EXPLAIN
# The file paths are relative to the location of final.py.
# This allows the program to find the CSV files regardless of
# the working directory. Deployment also requires requirements.txt.
APP_FOLDER = Path(__file__).parent
LISTINGS_FILE = APP_FOLDER / "airbnb_camb_listings.csv"
REVIEWS_FILE = APP_FOLDER / "airbnb_camb_reviews.csv"

# Defines the constants used throughout the program, including
# chart colors, review limits, years, month names and page names.
# This makes the program easier to maintain and update.
SMALL_GROUP = 10
TOP_LISTINGS = 10
FIRST_YEAR = 2015
LAST_YEAR = 2025
FEW_REVIEWS = 60
MIN_COPY_LENGTH = 5
MONTH_NAMES = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]
HIGHLIGHT_COLOR = "#257de0"
LOW_COLOR = "#f47230"
OTHER_COLOR = "#949494"
GRID_COLOR = "#e7e7e7"
MAP_ZOOM = 13.5
PAGE_NAMES = ["Home", "1. Median price", "2. Most-reviewed listings",
              "3. Busiest months", "About the data"]
MAP_TOP_COLOR = [37, 125, 224]
MAP_OTHER_COLOR = [110, 110, 110]

#[STR_CLEAN] IDENTIFY & EXPLAIN
# This function uses split() and join() to remove unnecessary spaces.
# It is needed to make listing names consistent and easier to read.
# Example: "Private   Room" becomes "Private Room".
def clean_name(name):
    return " ".join(str(name).split())

# Reads and cleans the listings CSV file by removing unnecessary
# information, formatting names and converting review dates.
# This prepares the data for analysis throughout the application.
def load_listings(path=LISTINGS_FILE):
    listings = pd.read_csv(path)
    listings = listings.drop(columns=["neighbourhood_group"])
    listings["name"] = listings["name"].apply(clean_name)
    listings["last_review"] = pd.to_datetime(listings["last_review"])
    return listings

# Reads the reviews CSV file and converts the dates into
# datetime values so reviews can be analyzed by month and year.
def load_reviews(path=REVIEWS_FILE):
    reviews = pd.read_csv(path)
    reviews["date"] = pd.to_datetime(reviews["date"])
    return reviews

# Compares the sorted review dates of each listing and removes
# repeated review histories containing five or more reviews
# to avoid counting copied reviews more than once.
def drop_copied_reviews(reviews):
    date_lists = reviews.groupby("listing_id")["date"].apply(lambda dates: tuple(sorted(dates)))
    long_lists = date_lists[date_lists.apply(len) >= MIN_COPY_LENGTH]
    copies = long_lists[long_lists.duplicated()].index
    return reviews[~reviews["listing_id"].isin(copies)]

# Combines the listings and reviews datasets using their IDs
# so reviews can be analyzed by neighborhood.
def add_neighbourhood(reviews, listings):
    areas = listings[["id", "neighbourhood"]]
    linked = reviews.merge(areas, left_on="listing_id", right_on="id")
    return linked.drop(columns=["id"])

# Formats numerical values as dollar amounts to make
# accommodation prices easier to read.
def format_dollars(amount):
    if amount == int(amount):
        return f"${amount:,.0f}"
    return f"${amount:,.2f}"

# Displays the home page and introduces the purpose of the
# application and the three questions users can explore.
def show_home():
    st.header("Welcome")
    st.write("This app is for visitors to the Boston area who are looking for "
             "a place to stay in Cambridge, Massachusetts.")
    st.write("Use the menu on the left to answer three questions:")
    st.markdown(
        "1. What is the median nightly price of Airbnb listings in `<neighborhood>` "
        "for `<room type>`?\n"
        "2. Which Airbnb listings in `<neighborhood>` have the most reviews within "
        "`<price range>` and for `<stay length>`?\n"
        "3. Which months have the highest and lowest Airbnb review activity in "
        "`<neighborhood>` during `<year>`?")
    st.write("Cambridge is its own city, across the Charles River from Boston. "
             "The data covers Cambridge only, so the app shows no Boston listings.")

# Calculates the median price and number of priced listings
# for each neighborhood and the selected room type.
# This allows users to compare accommodation prices.
def median_price_by_neighbourhood(listings, room_type):
    priced = listings[(listings["room_type"] == room_type) & listings["price"].notna()]
    summary = priced.groupby("neighbourhood")["price"].agg(["median", "count"])
    return summary.sort_values("median")

# Creates a bar chart comparing median prices across neighborhoods
# and highlights the neighborhood selected by the user.
def draw_price_chart(summary, selected, room_type):
    #[LIST_COMP] IDENTIFY & EXPLAIN
    # This list comprehension assigns a color to each neighborhood.
    # It helps users distinguish their selected neighborhood.
    # Example: If West Cambridge is selected, its bar becomes
    # blue while the other neighborhoods remain gray.
    colors = [HIGHLIGHT_COLOR if name == selected else OTHER_COLOR for name in summary.index]

    fig, ax = plt.subplots(figsize=(7, 0.4 * len(summary) + 1.2))
    ax.barh(summary.index, summary["median"], color=colors, height=0.5)

    ax.set_title(f"Median nightly price by neighbourhood: {room_type}", loc="left", pad=30)
    ax.set_xlabel("Median nightly price (US dollars)")
    ax.set_ylabel("Neighbourhood")
    ax.xaxis.set_major_formatter("${x:,.0f}")
    ax.set_xlim(0, summary["median"].max() * 1.15)
    ax.grid(axis="x", color=GRID_COLOR)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    legend_items = [Patch(color=OTHER_COLOR, label="Other neighbourhoods")]
    if selected in summary.index:
        price = summary.loc[selected, "median"]
        ax.text(price, selected, " " + format_dollars(price), va="center")
        legend_items.insert(0, Patch(color=HIGHLIGHT_COLOR, label=selected))
    ax.legend(handles=legend_items, loc="lower left", bbox_to_anchor=(0, 1),
              ncol=2, frameon=False)

    st.pyplot(fig)
    plt.close(fig)

# Allows users to select a neighborhood and room type to view
# the median nightly price and compare it with other neighborhoods.
def show_median_price(listings):
    st.header("Question 1: Median nightly price")

    neighbourhoods = sorted(listings["neighbourhood"].unique())
    room_types = sorted(listings["room_type"].unique())
    left, right = st.columns(2)
    neighbourhood = left.selectbox("Neighbourhood", neighbourhoods, key="price_neighbourhood")
    room_type = right.selectbox("Room type", room_types)

    st.subheader(f"What is the median nightly price of Airbnb listings "
                 f"in {neighbourhood} for {room_type}?")
    
    summary = median_price_by_neighbourhood(listings, room_type)

    if neighbourhood in summary.index:
        price = summary.loc[neighbourhood, "median"]
        count = summary.loc[neighbourhood, "count"]
        word = "listing" if count == 1 else "listings"
        st.metric("Median nightly price", format_dollars(price))
        st.caption(f"Based on {count} {word} with a price.")
        if count < SMALL_GROUP:
            st.warning(f"Only {count} {word} here, so one unusual price "
                       "can move this median a lot.")
    else:
        st.warning(f"There are no {room_type} listings with a price in {neighbourhood}. "
                   "Try another neighbourhood or room type.")

    draw_price_chart(summary, neighbourhood, room_type)

    with st.expander("See the numbers behind the chart"):
        table = summary.sort_values("median", ascending=False)
        table = table.rename(columns={"median": "Median price ($)",
                                      "count": "Listings with a price"})
        st.dataframe(table)

    missing = listings["price"].isna().sum()
    st.caption(f"Prices are the nightly prices listed in September 2026. "
               f"{missing} of {len(listings):,} listings show no price and are left out.")

# Filters listings by neighborhood, price, minimum stay and
# availability, then sorts them by review counts.
# This helps users find popular listings that meet their preferences.
def find_most_reviewed(listings, neighbourhood, lowest, highest, nights):
    matches = listings[
        (listings["neighbourhood"] == neighbourhood)
        & listings["price"].between(lowest, highest)
        & (listings["minimum_nights"] <= nights)
        & (listings["availability_365"] > 0)
    ]
    return matches.sort_values(["number_of_reviews_ltm", "number_of_reviews"], ascending=False)

# Creates a layer of map dots with specific colors and sizes
# to distinguish the top listings from the other results.
def make_dot_layer(points, color, size):
    return pdk.Layer(
        "ScatterplotLayer",
        data=points,
        get_position="[longitude, latitude]",
        get_fill_color=color,
        get_line_color=[255, 255, 255],
        get_radius=20,
        radius_min_pixels=size,
        line_width_min_pixels=1,
        stroked=True,
        pickable=True,
        auto_highlight=True,
    )

# Displays the matching listings on a map and highlights
# the top ten so users can compare their locations.
def draw_listings_map(matches, top):
    points = matches[["name", "room_type", "latitude", "longitude",
                      "number_of_reviews_ltm"]].copy()
    points["price_text"] = matches["price"].apply(format_dollars)
    top_points = points.loc[top.index]
    other_points = points.drop(index=top.index)

    layers = []
    if not other_points.empty:
        layers.append(make_dot_layer(other_points, MAP_OTHER_COLOR, 5))
    layers.append(make_dot_layer(top_points, MAP_TOP_COLOR, 8))

    view = pdk.ViewState(
        latitude=float(points["latitude"].min() + points["latitude"].max()) / 2,
        longitude=float(points["longitude"].min() + points["longitude"].max()) / 2,
        zoom=MAP_ZOOM,
    )
    tooltip = {"text": "{name}\n{room_type}, {price_text} per night\n"
                       "{number_of_reviews_ltm} reviews in the last 12 months"}
    st.pydeck_chart(pdk.Deck(map_style=None, initial_view_state=view,
                             layers=layers, tooltip=tooltip))

# Allows users to filter Airbnb listings based on their preferences
# and displays the most-reviewed results in a table and map.
def show_most_reviewed(listings):
    st.header("Question 2: Most-reviewed listings")

    neighbourhoods = sorted(listings["neighbourhood"].unique())
    neighbourhood = st.selectbox("Neighbourhood", neighbourhoods, key="reviews_neighbourhood")

    #[DICT_DRIVEN] AUGMENT
    # A dictionary controls the room type choices and their labels.
    # This makes the choices easier to understand while allowing
    # the program to filter using the original room type values.
    # Example: "Entire apartment or home" represents "Entire home/apt".
    # Previous version:
    # room_types = sorted(listings["room_type"].unique())
    # room_type = st.selectbox("Room Type", room_types, key="reviews_room_type")

    # Augmented version:
    room_types = {
        "Entire home/apt": "Entire apartment or home",
        "Private room": "Private room",
        "Hotel room": "Hotel room"
    }
    room_type = st.selectbox("Room Type", list(room_types.keys()),
                             format_func=room_types.get, key="reviews_room_type")

    left, middle, right = st.columns(3)
    lowest = left.number_input("Lowest price per night ($)", min_value=0, value=0, step=25)
    highest = middle.number_input("Highest price per night ($)", min_value=0, value=300, step=25)
    nights = right.number_input("Nights you plan to stay", min_value=1, value=3, step=1)

    if lowest > highest:
        st.error("The lowest price is above the highest price. "
                 "Lower the first number or raise the second.")
        return

    night_word = "night" if nights == 1 else "nights"
    price_range = f"{format_dollars(lowest)} to {format_dollars(highest)}".replace("$", "\\$")
    st.subheader(f"Which Airbnb listings in {neighbourhood} have the most reviews within "
                 f"{price_range} and for {nights} {night_word}?")

    # Original AI-generated code:
    # matches = find_most_reviewed(listings, neighbourhood, lowest, highest, nights)
    # Augmented version:
    # Filters listings using the selected room type.
    matches = find_most_reviewed(listings, neighbourhood, lowest, highest, nights)
    matches = matches[matches["room_type"] == room_type]

    if matches.empty:
        st.warning("No listings match these choices. Try a wider price range, "
                   "a longer stay, another room type or another neighbourhood.")
    else:
        top = matches.head(TOP_LISTINGS)
        match_word = "listing matches" if len(matches) == 1 else "listings match"
        st.write(f"{len(matches)} {match_word}. Showing the top {len(top)} "
                 "by reviews in the last 12 months.")

        table = top[["name", "number_of_reviews_ltm", "price", "minimum_nights",
                     "room_type", "number_of_reviews"]]
        table = table.astype({"price": int, "minimum_nights": int})
        table = table.rename(columns={"name": "Listing",
                                      "number_of_reviews_ltm": "Reviews, last 12 months",
                                      "price": "Price per night ($)",
                                      "minimum_nights": "Minimum nights",
                                      "room_type": "Room type",
                                      "number_of_reviews": "Reviews, all time"})
        table = table.reset_index(drop=True)
        table.insert(0, "Rank", table.index + 1)
        st.table(table)

        draw_listings_map(matches, top)
        st.caption("Blue dots are the listings in the table and grey dots are the other matches. "
                   "Hover over a dot for details. Positions are approximate: Airbnb moves each "
                   "listing up to about 150 metres from its real address for privacy, and some "
                   "listings share a position, so one dot can hide another.")

    in_area = listings[listings["neighbourhood"] == neighbourhood]
    bookable = in_area[in_area["price"].notna() & (in_area["availability_365"] > 0)]
    left_out = len(in_area) - len(bookable)
    st.caption(f"{left_out} of the {len(in_area)} listings in {neighbourhood} are left out "
               "because they show no price or no available days in the next year. "
               "A listing matches when its minimum stay is no longer than your stay. "
               "Review counts hint at how often a place is booked. "
               "They do not say how much guests liked it.")

#[LOOP_VS_PANDAS] REVISE / REWRITE
# Calculates monthly review counts using a dictionary and loops.
# It then calculates the same results with Pandas and compares them.
# This is needed to verify that the manual calculation is correct.
# Example: Three January reviews and two February reviews produce
# counts of 3 and 2, while months without reviews remain at zero.

# Original AI-generated code:
# def count_reviews_by_month(reviews, neighbourhood, year):
#     chosen = reviews[(reviews["neighbourhood"] == neighbourhood)
#                      & (reviews["date"].dt.year == year)]
#     counts = chosen.groupby(chosen["date"].dt.month).size()
#     return counts.reindex(range(1, 13), fill_value=0)

# Rewritten version:
def count_reviews_by_month(reviews, neighbourhood, year):
    # Create an empty dictionary.
    counts = {}
    # Set the initial review count of each month to zero.
    for month in range(1, 13):
        counts[month] = 0
    # Loop through the neighborhoods and review dates.
    for area, date in zip(reviews["neighbourhood"], reviews["date"]):
        # Check whether the neighborhood and year match.
        if area == neighbourhood and date.year == year:
            # Add one review to the corresponding month.
            month = date.month
            counts[month] += 1
    # Convert the dictionary into a Pandas Series.
    loop_counts = pd.Series(counts)
    # Calculate the same results using Pandas.
    chosen = reviews[(reviews["neighbourhood"] == neighbourhood)
                     & (reviews["date"].dt.year == year)]
    pandas_counts = chosen.groupby(chosen["date"].dt.month).size()
    pandas_counts = pandas_counts.reindex(range(1, 13), fill_value=0)
    # Check that both calculations match.
    assert loop_counts.equals(pandas_counts), "Monthly counts do not match"
    return loop_counts

# Combines month names into a readable sentence when multiple
# months have the same number of reviews.
def join_names(names):
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]

# Finds the months with a specific review count and formats
# the results into a sentence for the user.
def describe_months(counts, value):
    names = [MONTH_NAMES[month - 1] for month in counts.index if counts[month] == value]
    word = "review" if value == 1 else "reviews"
    each = " each" if len(names) > 1 else ""
    return f"{join_names(names)}, with {value} {word}{each}"

# Creates a line chart of monthly reviews and highlights the
# highest and lowest months to make comparisons easier.
def draw_month_chart(counts, neighbourhood, year):
    short_names = [name[:3] for name in MONTH_NAMES]
    highest = counts[counts == counts.max()]
    lowest = counts[counts == counts.min()]

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(short_names, counts.values, color=HIGHLIGHT_COLOR, linewidth=2,
            marker="o", markersize=4, label="Reviews per month")
    ax.scatter([short_names[month - 1] for month in highest.index], highest.values,
               color=HIGHLIGHT_COLOR, s=90, zorder=3, clip_on=False, label="Highest")
    ax.scatter([short_names[month - 1] for month in lowest.index], lowest.values,
               color=LOW_COLOR, s=90, zorder=3, clip_on=False, label="Lowest")

    ax.set_title(f"Reviews per month in {neighbourhood}, {year}", loc="left", pad=30)
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of reviews")
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color=GRID_COLOR)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)

    st.pyplot(fig)
    plt.close(fig)

# Allows users to select a neighborhood and year to see
# which months have the highest and lowest review activity.
def show_busiest_months(reviews):
    st.header("Question 3: Busiest and quietest months")

    neighbourhoods = sorted(reviews["neighbourhood"].unique())
    years = list(range(LAST_YEAR, FIRST_YEAR - 1, -1))
    left, right = st.columns(2)
    neighbourhood = left.selectbox("Neighbourhood", neighbourhoods, key="months_neighbourhood")
    year = right.selectbox("Year", years)

    st.subheader(f"Which months have the highest and lowest Airbnb review activity "
                 f"in {neighbourhood} during {year}?")

    counts = count_reviews_by_month(reviews, neighbourhood, year)
    total = counts.sum()

    if total == 0:
        st.warning(f"There are no reviews for {neighbourhood} in {year}. "
                   "Try another year or neighbourhood.")
        return

    st.write(f"**Highest:** {describe_months(counts, counts.max())}.")
    st.write(f"**Lowest:** {describe_months(counts, counts.min())}.")
    if total < FEW_REVIEWS:
        st.warning(f"Only {total} reviews that year, so the highest and lowest months "
                   "are mostly down to chance.")

    draw_month_chart(counts, neighbourhood, year)

    with st.expander("See the numbers behind the chart"):
        table = pd.DataFrame({"Month": MONTH_NAMES, "Reviews": counts.values})
        st.table(table)

    st.caption(f"{total:,} reviews in {neighbourhood} during {year}. "
               "A review is written after a stay and not every guest writes one, "
               "so reviews are only a sign of how busy a month was. "
               "Only listings still on Airbnb in September 2026 are counted, "
               "so earlier years look quieter than they really were. "
               "Hotel reviews that were copied to every room type are counted once.")

# Displays the source, statistics and limitations of the data
# so users understand where the information comes from.
def show_about_data(listings, reviews, counted_reviews):
    st.header("About the data")
    st.write("The listings and reviews come from Inside Airbnb's September 2026 snapshot "
             "of Cambridge, MA (CC BY 4.0): https://insideairbnb.com/get-the-data/")

    first, second, third = st.columns(3)
    first.metric("Listings", f"{len(listings):,}")
    second.metric("Listings with a price", f"{listings['price'].notna().sum():,}")
    third.metric("Reviews", f"{len(reviews):,}")

    no_price = listings["price"].isna().sum()
    no_days = (listings["availability_365"] == 0).sum()
    copied = len(reviews) - len(counted_reviews)
    st.write("Things to keep in mind:")
    st.markdown(
        f"- {no_price} listings show no price, so anything about price leaves them out.\n"
        f"- {no_days} listings show no available days in the next year. "
        "Question 2 leaves them out.\n"
        f"- {copied} hotel reviews were copied to every room type of the same hotel. "
        "Question 3 counts each of them once.\n"
        "- Map positions are approximate, because Airbnb moves each listing "
        "up to about 150 metres from its real address for privacy.\n"
        "- Reviews hint at how often a place is booked. "
        "They do not say how much guests liked it.")

    with st.expander("See the first ten listings"):
        preview_columns = ["name", "neighbourhood", "room_type", "price",
                           "minimum_nights", "number_of_reviews"]
        st.dataframe(listings[preview_columns].head(10))

st.title("Airbnb in Cambridge, MA")

#[INPUT_CHECK] IDENTIFY & EXPLAIN
# Uses try/except to handle missing CSV files and if statements
# in Question 2 to prevent invalid price ranges.
# These checks are needed to prevent errors during execution.
# Example: If the reviews CSV file is missing, the program
# displays an error message and stops running.
# If the lowest price is $300 and the highest is $100,
# Question 2 displays an error instead of processing the results.
try:
    listings = load_listings()
    reviews = load_reviews()
except FileNotFoundError as error:
    st.error(f"Could not find the data file {error.filename}. "
             "Put both CSV files in the same folder as this program.")
    st.stop()

# Prepares the review data and displays the page selected by the user.
counted_reviews = add_neighbourhood(drop_copied_reviews(reviews), listings)

page = st.sidebar.radio("Go to", PAGE_NAMES)

if page == "Home":
    show_home()
elif page == "1. Median price":
    show_median_price(listings)
elif page == "2. Most-reviewed listings":
    show_most_reviewed(listings)
elif page == "3. Busiest months":
    show_busiest_months(counted_reviews)
else:
    show_about_data(listings, reviews, counted_reviews)

st.caption("Data: Inside Airbnb, Cambridge MA, September 2026 (CC BY 4.0).")