// scripts/deploy.js
// ==================
// Run with: npx hardhat run scripts/deploy.js --network localhost
//
// This script:
//   1. Deploys FLLogger with minParticipants = 3
//   2. Registers 5 hospital wallets (Hardhat test accounts)
//   3. Saves the contract address + ABI to deployment.json
//      (blockchain.py reads this file to connect)

const { ethers } = require("hardhat");
const fs = require("fs");
const path = require("path");

async function main() {
  const [aggregator, hospitalA, hospitalB, hospitalC, hospitalD, hospitalE] =
    await ethers.getSigners();

  console.log("Deploying FLLogger...");
  console.log("Aggregator address:", aggregator.address);

  // Deploy the contract
  const FLLogger = await ethers.getContractFactory("FLLogger");
  const contract = await FLLogger.deploy(3); // minParticipants = 3
  await contract.waitForDeployment();

  const contractAddress = await contract.getAddress();
  console.log("FLLogger deployed to:", contractAddress);

  // Register the 5 hospital test wallets
  const hospitals = [
    { signer: hospitalA, id: "Hospital-A" },
    { signer: hospitalB, id: "Hospital-B" },
    { signer: hospitalC, id: "Hospital-C" },
    { signer: hospitalD, id: "Hospital-D" },
    { signer: hospitalE, id: "Hospital-E" },
  ];

  for (const { signer, id } of hospitals) {
    const tx = await contract.registerHospital(signer.address, id);
    await tx.wait();
    console.log(`Registered ${id}: ${signer.address}`);
  }

  // Save deployment info for blockchain.py
  const deployment = {
    contractAddress,
    aggregatorAddress: aggregator.address,
    hospitalAddresses: hospitals.map(h => h.signer.address),
    hospitalIds: hospitals.map(h => h.id),
    network: "localhost",
    deployedAt: new Date().toISOString(),
    abi: JSON.parse(
      fs.readFileSync(
        path.join(__dirname, "../artifacts/contracts/FLLogger.sol/FLLogger.json"),
        "utf8"
      )
    ).abi
  };

  fs.writeFileSync(
    path.join(__dirname, "../deployment.json"),
    JSON.stringify(deployment, null, 2)
  );

  console.log("\nDeployment info saved to deployment.json");
  console.log("Now run: python blockchain.py --test");
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
