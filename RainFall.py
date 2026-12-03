            'Percentile': ['10th', '25th', '50th (Median)', '75th', '90th'],
            'Historical (mm)': historical_percentiles,
            'Predicted (mm)': predicted_percentiles
        })
        
        st.write("Rainfall Percentile Comparison:")
        st.dataframe(risk_df)

# About Page
elif page == "ℹ️ About":
    st.markdown("""
    ### 🌧️ About This Dashboard
    
    This interactive dashboard provides comprehensive analysis and predictions for rainfall patterns across different regions of India.
    
    #### 🎯 Key Features:
    - Historical rainfall analysis
    - Region-wise comparisons
    - Future rainfall predictions
    - Monthly pattern analysis
    - Risk assessment
    
    #### 📊 Data Source:
    The data used in this dashboard covers rainfall measurements from 1901 to 2020 across various subdivisions of India.
    
    #### 🔬 Methodology:
    - Random Forest Regression for predictions
    - Historical pattern analysis
    - Seasonal decomposition
    - Trend analysis
    
    #### 📈 Model Performance:
    The prediction model is regularly updated and validated using historical data to ensure accuracy.
    
    #### 👥 Contact:
    For questions or feedback, please reach out to [sahilbopche3@gmail.com]
    """)

# Footer with animation
st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px; animation: fadeIn 1s ease-in;'>
        Made with ❤️ using Streamlit | Data Source: Indian Meteorological Department
    </div>
""", unsafe_allow_html=True)
