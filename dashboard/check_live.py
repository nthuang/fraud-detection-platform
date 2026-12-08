"""Read-only Streamlit smoke check against FRAUD_API_URL (same setting as the UI).

Run in a healthy demo: docker compose -f compose.demo.yaml exec dashboard \
python dashboard/check_live.py
"""
from pathlib import Path
from streamlit.testing.v1 import AppTest


def main():
    app = AppTest.from_file(str(Path(__file__).with_name('app.py')), default_timeout=60).run()
    assert not app.exception and not app.error, 'Initial dashboard load failed'
    for page in ['Executive Overview', 'Transaction Explorer', 'Investigation Center',
                 'Model Explainability', 'Model Monitoring', 'Model Management']:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, [str(x.value) for x in app.exception]
        assert not app.error, [str(x.value) for x in app.error]
        assert app.header, f'{page}: no page rendered; verify completed replay data'
        if page == 'Model Explainability':
            assert app.checkbox, 'No high-risk sample is available for explanation'
            app.checkbox[0].check().run()
            assert not app.exception and not app.error, 'SHAP explanation failed'
            assert app.dataframe, 'SHAP contributions were not rendered'
        print('PASS:', page, flush=True)


if __name__ == '__main__':
    main()
