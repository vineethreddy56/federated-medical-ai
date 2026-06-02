// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * FLLogger.sol — Federated Learning Audit Contract
 * ==================================================
 * Deployed once by the aggregator (contract owner).
 * Hospitals are registered before training begins.
 * Each FL round appends one immutable log entry.
 *
 * Why on-chain vs a regular database?
 *   A database can be edited by whoever controls the server.
 *   A blockchain log cannot be altered by anyone — not even the owner.
 *   This matters for HIPAA audits, research reproducibility,
 *   and multi-party trust (no single hospital runs the log).
 *
 * Gas cost estimate (Ethereum mainnet):
 *   registerHospital:  ~45,000 gas  (~$1.50 at 30 gwei)
 *   logRound:          ~85,000 gas  (~$2.80 at 30 gwei)
 *   For a local Hardhat node: gas is free / irrelevant.
 */

contract FLLogger {

    // ─────────────────────────────────────────────
    // Data Structures
    // ─────────────────────────────────────────────

    struct RoundLog {
        uint256 roundNumber;        // FL round index (1-based)
        bytes32 modelWeightHash;    // SHA-256 of aggregated weights
        uint256 timestamp;          // block.timestamp (Unix seconds)
        address[] participants;     // hospital wallet addresses who contributed
        uint256 accuracy;           // model accuracy × 10000 (e.g. 9512 = 95.12%)
        uint256 numParticipants;    // redundant but cheaper to read than .length
        bool flaggedForReview;      // set true if anomalous update detected
    }

    struct Hospital {
        address wallet;             // Ethereum address
        string hospitalId;          // human-readable ID (e.g. "Hospital-A")
        bool isRegistered;
        uint256 roundsParticipated; // cumulative contribution counter
    }

    // ─────────────────────────────────────────────
    // State Variables
    // ─────────────────────────────────────────────

    address public owner;                                  // aggregator wallet
    uint256 public totalRounds;                            // rounds logged so far
    uint256 public minParticipants;                        // round validity threshold

    mapping(uint256 => RoundLog) public rounds;            // roundNumber → log
    mapping(address => Hospital) public hospitals;         // wallet → hospital info
    address[] public registeredHospitals;                  // iterable list

    // ─────────────────────────────────────────────
    // Events (indexed = searchable via eth_getLogs)
    // ─────────────────────────────────────────────

    event RoundLogged(
        uint256 indexed roundNumber,
        bytes32 modelWeightHash,
        uint256 accuracy,
        uint256 numParticipants,
        uint256 timestamp
    );

    event HospitalRegistered(
        address indexed wallet,
        string hospitalId
    );

    event RoundFlagged(
        uint256 indexed roundNumber,
        string reason
    );

    // ─────────────────────────────────────────────
    // Modifiers
    // ─────────────────────────────────────────────

    modifier onlyOwner() {
        require(msg.sender == owner, "FLLogger: caller is not the owner");
        _;
    }

    modifier onlyRegistered() {
        require(
            hospitals[msg.sender].isRegistered,
            "FLLogger: caller is not a registered hospital"
        );
        _;
    }

    modifier roundExists(uint256 roundNumber) {
        require(roundNumber > 0 && roundNumber <= totalRounds, "FLLogger: round does not exist");
        _;
    }

    // ─────────────────────────────────────────────
    // Constructor
    // ─────────────────────────────────────────────

    constructor(uint256 _minParticipants) {
        owner = msg.sender;
        minParticipants = _minParticipants;
        totalRounds = 0;
    }

    // ─────────────────────────────────────────────
    // Hospital Management
    // ─────────────────────────────────────────────

    /**
     * @notice Register a hospital wallet so it can participate in rounds.
     * @dev Only the owner (aggregator) can register hospitals.
     *      In production, add a multi-sig or DAO vote for registration.
     */
    function registerHospital(
        address wallet,
        string calldata hospitalId
    ) external onlyOwner {
        require(!hospitals[wallet].isRegistered, "FLLogger: already registered");
        require(wallet != address(0), "FLLogger: zero address");

        hospitals[wallet] = Hospital({
            wallet: wallet,
            hospitalId: hospitalId,
            isRegistered: true,
            roundsParticipated: 0
        });

        registeredHospitals.push(wallet);
        emit HospitalRegistered(wallet, hospitalId);
    }

    // ─────────────────────────────────────────────
    // Round Logging
    // ─────────────────────────────────────────────

    /**
     * @notice Log one completed FL training round.
     * @param roundNumber     The round index (must be sequential).
     * @param modelWeightHash SHA-256 hash of the aggregated model weights (bytes32).
     * @param participantAddrs Array of hospital wallet addresses that contributed.
     * @param accuracyBps     Model accuracy in basis points (e.g. 9512 = 95.12%).
     *                        Using integer math avoids floating-point on-chain.
     *
     * Why bytes32 for the hash?
     *   SHA-256 produces 32 bytes. bytes32 is the exact Solidity type for this.
     *   Python's hashlib.sha256().digest() → 32 bytes → pass as bytes32 to Web3.py.
     */
    function logRound(
        uint256 roundNumber,
        bytes32 modelWeightHash,
        address[] calldata participantAddrs,
        uint256 accuracyBps
    ) external onlyOwner {
        require(roundNumber == totalRounds + 1, "FLLogger: rounds must be sequential");
        require(participantAddrs.length >= minParticipants, "FLLogger: too few participants");
        require(accuracyBps <= 10000, "FLLogger: accuracy exceeds 100%");

        // Verify all participants are registered hospitals
        for (uint256 i = 0; i < participantAddrs.length; i++) {
            require(
                hospitals[participantAddrs[i]].isRegistered,
                "FLLogger: unregistered participant"
            );
            // Increment each hospital's contribution counter
            hospitals[participantAddrs[i]].roundsParticipated++;
        }

        // Write the immutable log entry
        rounds[roundNumber] = RoundLog({
            roundNumber:      roundNumber,
            modelWeightHash:  modelWeightHash,
            timestamp:        block.timestamp,
            participants:     participantAddrs,
            accuracy:         accuracyBps,
            numParticipants:  participantAddrs.length,
            flaggedForReview: false
        });

        totalRounds++;

        emit RoundLogged(
            roundNumber,
            modelWeightHash,
            accuracyBps,
            participantAddrs.length,
            block.timestamp
        );
    }

    // ─────────────────────────────────────────────
    // Security: Flag Suspicious Rounds
    // ─────────────────────────────────────────────

    /**
     * @notice Flag a round for manual review (e.g. poisoning attack detected).
     * @dev Does NOT delete the round — deletion would break the audit trail.
     *      Flags are advisory; off-chain systems decide how to handle them.
     */
    function flagRound(
        uint256 roundNumber,
        string calldata reason
    ) external onlyOwner roundExists(roundNumber) {
        rounds[roundNumber].flaggedForReview = true;
        emit RoundFlagged(roundNumber, reason);
    }

    // ─────────────────────────────────────────────
    // Read Functions (free — no gas)
    // ─────────────────────────────────────────────

    /**
     * @notice Fetch the full log for a given round.
     */
    function getRound(uint256 roundNumber)
        external
        view
        roundExists(roundNumber)
        returns (RoundLog memory)
    {
        return rounds[roundNumber];
    }

    /**
     * @notice Get all rounds as an array (gas-heavy — use only off-chain).
     */
    function getAllRounds() external view returns (RoundLog[] memory) {
        RoundLog[] memory all = new RoundLog[](totalRounds);
        for (uint256 i = 1; i <= totalRounds; i++) {
            all[i - 1] = rounds[i];
        }
        return all;
    }

    /**
     * @notice How many rounds has a given hospital participated in?
     */
    function getHospitalContributions(address wallet)
        external
        view
        returns (uint256)
    {
        return hospitals[wallet].roundsParticipated;
    }

    /**
     * @notice Verify that a round produced a specific model hash.
     *         Used by auditors: recompute hash from weights file, check against chain.
     */
    function verifyRoundHash(uint256 roundNumber, bytes32 expectedHash)
        external
        view
        roundExists(roundNumber)
        returns (bool)
    {
        return rounds[roundNumber].modelWeightHash == expectedHash;
    }

    /**
     * @notice Return all registered hospital addresses.
     */
    function getRegisteredHospitals() external view returns (address[] memory) {
        return registeredHospitals;
    }
}
