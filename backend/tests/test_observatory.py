from unittest import TestCase
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.recommendation import observatory


class ObservatoryTests(TestCase):
    def test_disabled_and_authentication(self):
        app = FastAPI()
        app.include_router(observatory.router())
        client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 12345))
        with patch.dict('os.environ', {'ATARAXIA_OBSERVATORY': '0'}):
            self.assertEqual(client.get('/observatory/events').status_code, 404)
        with patch.dict('os.environ', {'ATARAXIA_OBSERVATORY': '1'}):
            self.assertEqual(client.get('/observatory/events', headers={'X-Forwarded-For':'127.0.0.1'}).status_code, 403)
            lan = TestClient(app, base_url='http://localhost', client=('192.168.1.5',12345))
            self.assertEqual(lan.get('/observatory/events').status_code, 403)
            self.assertEqual(client.get('/observatory/preview/missing').status_code, 404)

    def test_transaction_publication(self):
        with patch.object(observatory, 'record') as record:
            with self.assertRaises(ValueError):
                with observatory.committed('session') as pending:
                    pending.append(('recommendation', {'video': 'A'}))
                    raise ValueError
            record.assert_not_called()
            with observatory.committed('session') as pending:
                pending.append(('recommendation', {'video': 'A'}))
                record.assert_not_called()
            record.assert_called_once_with('session', 'recommendation', video='A')
