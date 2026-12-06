# Copyright: Ankitects Pty Ltd and contributors
# License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

from __future__ import annotations

from typing import TYPE_CHECKING

from aqt import gui_hooks
from aqt.qt import QAction, qconnect

from .home import XpHome
from .look import XpLook
from .review import XpReview

if TYPE_CHECKING:
    from aqt.main import AnkiQt


def setup(mw: AnkiQt) -> XpReview:
    review = XpReview(mw)
    review.home = XpHome(review)
    review.look = XpLook(review)
    action = QAction("Anki XP", mw)
    action.setCheckable(True)
    action.setToolTip(
        "The XP game in reviews: points, combos, quests, boss cards, trophies"
    )

    def opened() -> None:
        action.setChecked(review.on)
        review.look.restyle()
        mw.toolbar.draw()

    gui_hooks.profile_did_open.append(opened)

    def toggled(on: bool) -> None:
        if on == review.on:
            return
        review.set_on(on)
        review.look.restyle()
        mw.toolbar.draw()
        mw.reset()

    qconnect(action.toggled, toggled)
    mw.form.menuTools.addSeparator()
    mw.form.menuTools.addAction(action)
    return review
