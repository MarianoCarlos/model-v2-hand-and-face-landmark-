import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh


class HandLandmarkExtractor:
    def __init__(
        self,
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ):
        self.hands = mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.face = mp_face.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.7,
            min_tracking_confidence=min_tracking_confidence,
        )

    # ---------------------------------------------------
    # Normalize hand landmarks properly
    # ---------------------------------------------------
    def _normalize(self, landmarks):
        """
        Normalize landmarks relative to wrist and scale by
        distance from wrist to middle finger MCP (landmark 9).
        Also normalize global center in the SAME coordinate system.
        """

        # Wrist reference (landmark 0)
        wrist = landmarks[0].copy()

        # Center landmarks around wrist
        centered = landmarks - wrist

        # Scale using middle finger MCP distance
        scale = np.linalg.norm(centered[9]) + 1e-6

        normalized = centered / scale

        # Normalize global center using same transform
        global_center = centered.mean(axis=0) / scale

        return normalized, global_center

    # ---------------------------------------------------
    # Extract selected face reference points
    # ---------------------------------------------------
    def _get_face_points(self, results):
        if not results.multi_face_landmarks:
            return None, 1.0

        face_landmarks = results.multi_face_landmarks[0]

        indices = {
            "nose": 1,
            "chin": 152,
            "forehead": 10,
            "left_cheek": 234,
            "right_cheek": 454
        }

        points = {}

        for name, idx in indices.items():
            lm = face_landmarks.landmark[idx]
            points[name] = np.array([lm.x, lm.y, lm.z], dtype=np.float32)

        # Face scale normalization (chin to forehead distance)
        face_scale = np.linalg.norm(
            points["chin"] - points["forehead"]
        ) + 1e-6

        return points, face_scale

    # ---------------------------------------------------
    # Compute thumb-to-face distances (scale invariant)
    # ---------------------------------------------------
    def _compute_thumb_distances(self, thumb_tip, face_points, face_scale):
        distances = []

        for key in ["nose", "chin", "forehead", "left_cheek", "right_cheek"]:
            if face_points is None:
                distances.append(0.0)
            else:
                dist = np.linalg.norm(thumb_tip - face_points[key])
                dist /= face_scale  # make scale-invariant
                distances.append(dist)

        return np.array(distances, dtype=np.float32)

    # ---------------------------------------------------
    # Main extraction function
    # ---------------------------------------------------
    def extract(self, image_bgr):
        image_bgr = cv2.resize(image_bgr, (640, 480))
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        hand_results = self.hands.process(image_rgb)
        face_results = self.face.process(image_rgb)

        face_points, face_scale = self._get_face_points(face_results)

        if not hand_results.multi_hand_landmarks:
            return None

        # Initialize empty features
        left_hand = np.zeros((21, 3), dtype=np.float32)
        right_hand = np.zeros((21, 3), dtype=np.float32)

        left_global = np.zeros(3, dtype=np.float32)
        right_global = np.zeros(3, dtype=np.float32)

        left_distances = np.zeros(5, dtype=np.float32)
        right_distances = np.zeros(5, dtype=np.float32)

        for hand_landmarks, handedness in zip(
            hand_results.multi_hand_landmarks,
            hand_results.multi_handedness
        ):
            landmarks = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32
            )

            normalized, global_center = self._normalize(landmarks)

            thumb_tip = landmarks[4]

            distances = self._compute_thumb_distances(
                thumb_tip,
                face_points,
                face_scale
            )

            label = handedness.classification[0].label

            if label == "Left":
                left_hand = normalized
                left_global = global_center
                left_distances = distances
            else:
                right_hand = normalized
                right_global = global_center
                right_distances = distances

        features = np.concatenate([
            left_hand.flatten(),      # 63
            right_hand.flatten(),     # 63
            left_global,              # 3
            right_global,             # 3
            left_distances,           # 5
            right_distances           # 5
        ])

        return features