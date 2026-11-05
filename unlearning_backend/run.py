"""개발 서버 실행: python run.py"""
from app import create_app

app = create_app()

if __name__ == "__main__":
    # use_reloader=False: 리로더가 켜지면 작업 스레드가 두 번 생성될 수 있음
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
