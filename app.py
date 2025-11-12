import streamlit as st
import pickle
import pandas as pd


# Inject CSS with the image as background

import base64

def add_bg_from_local(image_file):
    with open(image_file, "rb") as file:
        encoded_string = base64.b64encode(file.read()).decode()
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-image: url(data:image/png;base64,{encoded_string});
            background-size: cover;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg_from_local("background.jpg")





st.markdown("""
    <style>
    .big-underline {
        text-decoration: underline;
        font-size: 40px !important;   /* Force Streamlit to use this */
        font-weight: bold;
        color: #FFC107;
    }
    </style>

    <p class="big-underline">IPL Prediction System</p>
""", unsafe_allow_html=True)





teams=['Sunrisers Hyderabad',
 'Mumbai Indians',
 'Royal Challengers Bengaluru',
 'Kolkata Knight Riders',
 'Kings XI Punjab',
 'Chennai Super Kings',
 'Rajasthan Royals',
 'Lucknow Super Giants',
 'Gujarat Titans',
 'Delhi Capitals']

cities=['Bangalore', 'Chandigarh', 'Delhi', 'Mumbai', 'Kolkata', 'Jaipur',
       'Hyderabad', 'Chennai', 'Cape Town', 'Port Elizabeth', 'Durban',
       'Centurion', 'East London', 'Johannesburg', 'Kimberley',
       'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
       'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
       'Rajkot', 'Kanpur', 'Indore', 'Bengaluru', 'Dubai', 'Sharjah',
       'Navi Mumbai', 'Lucknow', 'Guwahati', 'Mohali']
tab1, tab2 ,tab3= st.tabs(["WIN predictor",  "SCORE Predictor","POWERPLAY SCORE Predictor"])
# operation = st.selectbox(
#     "Choose an operation:",
#     ["WIN predictor", "SCORE Predictor"]
# )
with tab1:

    play = pickle.load(open('play.pkl', 'rb'))
    st.header('IPL Win Predictor :')

    col1, col2 = st.columns(2)

    with col1:
        batting_team = st.selectbox('Select the batting team', sorted(teams))

    # Filter the list so that the selected batting team is excluded
    available_bowling_teams = [team for team in teams if team != batting_team]

    with col2:
        bowling_team = st.selectbox('Select the bowling team', sorted(available_bowling_teams))

    selected_city = st.selectbox('Select host city', sorted(cities))

    target = st.number_input('Target', min_value=0, max_value=400, value=100, step=1)

    col3, col4, col5 = st.columns(3)

    with col3:
        score = st.number_input('Score', min_value=0, max_value=400, value=100, step=1)
    with col4:
        overs = st.number_input('Overs completed', min_value=0.0, max_value=19.6, value=10.0, step=0.1, format="%.1f")
    with col5:
        wickets = st.slider('Wickets', min_value=0, max_value=9, value=1, step=1)

    if st.button('Predict Probability'):
        runs_left = target - score
        balls_left = 120 - (overs * 6)
        wick = 10 - wickets
        ccr = score / overs
        rrr = (runs_left * 6) / balls_left

        input_df = pd.DataFrame(
            {'batting_team': [batting_team], 'bowling_team': [bowling_team], 'city': [selected_city],
             'runs_left': [runs_left], 'balls_left': [balls_left], 'wickets': [wick], 'total_runs_x': [target],
             'ccr': [ccr], 'rrr': [rrr]})

        result = play.predict_proba(input_df)
        loss = result[0][0]
        win = result[0][1]
        st.header(batting_team + "- " + str(round(win * 100)) + "%")
        st.header(bowling_team + "- " + str(round(loss * 100)) + "%")


    #app2:
with tab2:

    import streamlit as st
    import pickle
    import pandas as pd
    import numpy as np
    import xgboost
    from xgboost import XGBRegressor

    pipe = pickle.load(open('pipe.pkl', 'rb'))

    st.header('IPL First Inning Score Predictor :')

    col6, col7 = st.columns(2)

    with col6:
        batting_team = st.selectbox('Select batting team', sorted(teams))
        available_bowling_teams = [team for team in teams if team != batting_team]
    with col7:
        bowling_team = st.selectbox('Select bowling team', available_bowling_teams)

    city = st.selectbox('Select city', sorted(cities))

    col8, col9, col10 = st.columns(3)

    with col8:
        current_score = st.number_input('Current Score', min_value=0, max_value=400, value=100, step=1)
    with col9:
        over = st.number_input('Overs done(works for over>5)', min_value=0.0, max_value=19.6, value=10.0, step=0.1,
                               format="%.1f")
    with col10:
        wicket = st.slider('Wickets out', min_value=0, max_value=9, value=1, step=1)

    last_five = st.number_input('Runs scored in last 5 overs', min_value=0, max_value=200, value=50, step=1)

    if st.button('Predict Score'):
        balls_lefts = 120 - (over * 6)
        wickets_lefts = 10-wicket
        crrs = current_score / over

        input_df = pd.DataFrame(
            {'batting_team': [batting_team], 'bowling_team': [bowling_team], 'city': city,
             'current_score': [current_score], 'balls_left': [balls_lefts], 'wickets_left': [wickets_lefts], 'crr': [crrs],
             'last_five': [last_five]})
        result = pipe.predict(input_df)
        st.header("Predicted Score - " + str(int(result[0])))


with tab3:
    import streamlit as st
    import pickle
    import pandas as pd
    import numpy as np
    import xgboost
    from xgboost import XGBRegressor

    pipe3 = pickle.load(open('pipe3.pkl', 'rb'))

    st.header('IPL Powerplay Score Predictor :')

    col11, col12 = st.columns(2)

    with col11:
        batting_teama = st.selectbox('Select a batting team', sorted(teams))
        available_bowling_teams = [team for team in teams if team != batting_team]
    with col12:
        bowling_teama = st.selectbox('Select a bowling team', sorted(available_bowling_teams))

    citys = st.selectbox('Select a city', sorted(cities))

    col13, col14, col15 = st.columns(3)

    with col13:
        current_scorea = st.number_input('Current Scores', min_value=0, max_value=250, value=50, step=1)
    with col14:
        overa = st.number_input('Overs done (works for over>3)', min_value=0.0, max_value=5.6, value=3.0, step=0.1,
                               format="%.1f")
    with col15:
        wicketa = st.slider('Wicket out', min_value=0, max_value=9, value=2, step=1)

    last_fivea = st.number_input('Runs scored in last 2 overs', min_value=0, max_value=200, value=25, step=1)

    if st.button('Predict Powerplay Score'):
        balls_leftsa = 120 - (overa * 6)
        wickets_leftsa = 10-wicketa
        crrsa= current_scorea / overa

        input_df = pd.DataFrame(
            {'batting_team': [batting_teama], 'bowling_team': [bowling_teama], 'city': citys,
             'current_score': [current_scorea], 'balls_left': [balls_leftsa], 'wickets_left': [wickets_leftsa], 'crr': [crrsa],
             'last_five': [last_fivea]})
        result3 = pipe3.predict(input_df)
        st.header("Predicted Score - " + str(int(result3[0])))



