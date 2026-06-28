class SkillNormalizer:

    SKILL_MAP = {
        "nodejs": "Node.js",
        "node js": "Node.js",
        "node.js": "Node.js",

        "reactjs": "React",
        "react.js": "React",
        "react": "React",

        "nextjs": "Next.js",
        "next js": "Next.js",
        "next.js": "Next.js",

        "postgres": "PostgreSQL",
        "postgresql": "PostgreSQL",

        "js": "JavaScript",
        "javascript": "JavaScript",

        "ts": "TypeScript",
        "typescript": "TypeScript"
    }

    @classmethod
    def normalize(
        cls,
        skills: list[str]
    ) -> list[str]:

        normalized = []

        for skill in skills:

            key = skill.lower().strip()

            normalized.append(
                cls.SKILL_MAP.get(
                    key,
                    skill.strip()
                )
            )

        return list(set(normalized))