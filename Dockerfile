FROM python:3.14.3

WORKDIR /Assignment3/src

COPY requirements.txt /Assignment3/

RUN pip install --no-cache-dir -r /Assignment3/requirements.txt

COPY . /Assignment3/

CMD ["python", "main.py"]