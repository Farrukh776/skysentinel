import pandas as pd
import pytest
from hopsworks_common.client.exceptions import JobExecutionException

from skysentinel import feature_store as store


class _Exec:
    def __init__(self, status):
        self.final_status = status


class _Job:
    def __init__(self, outcomes):
        self.outcomes, self.runs = list(outcomes), 0

    def run(self, await_termination=True):
        self.runs += 1
        status = self.outcomes.pop(0)
        self.last = status
        if status == "FAILED":
            raise JobExecutionException("exceeded quota: small")

    def get_executions(self):
        return [_Exec(self.last)]


class _FG:
    name = "fake"

    def __init__(self, insert_fails, outcomes):
        self.insert_fails, self.materialization_job, self.inserts = insert_fails, _Job(outcomes), []

    def insert(self, df, write_options):
        self.inserts.append(write_options)
        if self.insert_fails and write_options["wait_for_job"]:
            raise JobExecutionException("exceeded quota: small")


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(store.time, "sleep", lambda s: None)


def test_refused_job_is_rerun_until_it_succeeds():
    fg = _FG(insert_fails=True, outcomes=["FAILED", "SUCCEEDED"])
    store.insert(fg, pd.DataFrame({"a": [1]}))
    assert len(fg.inserts) == 1 and fg.materialization_job.runs == 2  # data uploaded once, job re-run


def test_gives_up_after_retries():
    fg = _FG(insert_fails=True, outcomes=["FAILED"] * store.JOB_RETRIES)
    with pytest.raises(RuntimeError):
        store.insert(fg, pd.DataFrame({"a": [1]}))


def test_no_retry_when_first_job_succeeds_or_not_waiting():
    ok = _FG(insert_fails=False, outcomes=[])
    store.insert(ok, pd.DataFrame({"a": [1]}))
    fire = _FG(insert_fails=True, outcomes=[])
    store.insert(fire, pd.DataFrame({"a": [1]}), wait=False)
    assert ok.materialization_job.runs == 0 and fire.inserts == [{"wait_for_job": False}]
