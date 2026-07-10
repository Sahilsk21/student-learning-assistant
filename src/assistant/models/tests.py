"""Pydantic models for upcoming tests."""
from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, Field, field_validator


class UpcomingTest(BaseModel):
    """A scheduled assessment."""
    test_id: str
    subject: str
    test_name: str
    date: date
    topics: list[str] = Field(default_factory=list)
    duration_minutes: int = Field(default=60, ge=1)
    max_marks: int = Field(default=100, ge=1)

    @field_validator("date", mode="before")
    @classmethod
    def parse_date(cls, v: str | date) -> date:
        if isinstance(v, str):
            return datetime.strptime(v, "%Y-%m-%d").date()
        return v

    @property
    def days_until(self) -> int:
        """Return number of days until the test from today."""
        delta = self.date - date.today()
        return delta.days

    @property
    def is_overdue(self) -> bool:
        return self.days_until < 0

    @property
    def is_urgent(self) -> bool:
        """Urgent if within the next 7 days."""
        return 0 <= self.days_until <= 7


class UpcomingTestsData(BaseModel):
    """All upcoming tests for a student."""
    student_id: str
    upcoming_tests: list[UpcomingTest] = Field(default_factory=list)

    def get_sorted(self) -> list[UpcomingTest]:
        """Return tests sorted by date (soonest first), excluding overdue."""
        return sorted(
            [t for t in self.upcoming_tests if not t.is_overdue],
            key=lambda t: t.date,
        )

    def get_topics_under_test(self) -> list[str]:
        """Return all unique topics covered by upcoming tests."""
        topics: set[str] = set()
        for test in self.get_sorted():
            topics.update(test.topics)
        return list(topics)
