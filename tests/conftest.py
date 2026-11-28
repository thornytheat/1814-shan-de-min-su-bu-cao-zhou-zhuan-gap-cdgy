import pytest
from linenround.workflow import Session

@pytest.fixture(scope='session')
def session():
    return Session()
