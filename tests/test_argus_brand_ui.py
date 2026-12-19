"""Regression checks for the branded shell and calibrated native UI."""

import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from src.iot.dashboard import CaregiverDashboardServer
from src.iot.patient_ui import PatientCommunicationController, render_patient_communication_screen
from src.reach.companion import VirtualCompanionController, render_companion_window
from src.runtime.app_state import AppMode
from src.runtime.unified_ui import hit_test_nav_tab
from src.ui.brand import LIME, LOCKUP


class TestArgusBrandUI(unittest.TestCase):
    def test_public_brand_assets_preserve_lan_authentication(self) -> None:
        server = CaregiverDashboardServer(port=0, enable_lan=True, enable_experimental_controls=False)
        server.start(background=True)
        self.addCleanup(server.stop)
        with urlopen(server.url + "/", timeout=2) as response:
            self.assertTrue(response.url.endswith("/login"))
            self.assertIn(b'for="tok"', response.read())
        with urlopen(server.url + "/care.css", timeout=2) as response:
            self.assertIn(f"--lime:{LIME}".encode(), response.read())
        with urlopen(server.url + "/brand/argus-lockup.jpg", timeout=2) as response:
            self.assertEqual(response.headers.get_content_type(), "image/jpeg")
            self.assertEqual(response.read(), LOCKUP.read_bytes())
        for route in ("/api/state", "/care.js"):
            with self.assertRaises(HTTPError) as rejected:
                urlopen(server.url + route, timeout=2)
            self.assertEqual(rejected.exception.code, 401)
            rejected.exception.close()

        headers = {"Authorization": f"Bearer {server.auth_token}"}
        request = Request(server.url + "/", headers=headers)
        with urlopen(request, timeout=2) as response:
            self.assertIn(b'id="demoControls" hidden', response.read())

    def test_compact_assist_keeps_target_geometry_and_tab_hit_area(self) -> None:
        ctrl = PatientCommunicationController(layout_mode="paginated9")
        with_warning = render_patient_communication_screen(
            ctrl, width=800, height=480, top_inset_px=44, warning_banner_text="Calibrate gaze",
        )
        without_warning = render_patient_communication_screen(ctrl, width=800, height=480, top_inset_px=44)
        first_target_y = round(ctrl.buttons[0].y1 * 480)
        np.testing.assert_array_equal(with_warning[first_target_y:], without_warning[first_target_y:])
        self.assertEqual(hit_test_nav_tab(.5, 40 / 480, canvas_height=480), AppMode.MOBILITY_SIM)
        self.assertIsNone(hit_test_nav_tab(.5, 48 / 480, canvas_height=480))

    def test_companion_reduced_motion_uses_a_fixed_pose(self) -> None:
        companion = VirtualCompanionController()
        early = render_companion_window(companion, phase_s=.02, reduced_motion=True)
        late = render_companion_window(companion, phase_s=2.2, reduced_motion=True)
        np.testing.assert_array_equal(early, late)


if __name__ == "__main__":
    unittest.main()
