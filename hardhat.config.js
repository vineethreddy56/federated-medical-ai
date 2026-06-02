// hardhat.config.js
// ==================
// Hardhat is a local Ethereum development environment.
// It spins up a local node with 20 funded test wallets.
// No real ETH, no gas costs, instant transactions.
//
// Install: npm install --save-dev hardhat @nomicfoundation/hardhat-toolbox
// Run node: npx hardhat node          (keep this running)
// Deploy:   npx hardhat run scripts/deploy.js --network localhost

require("@nomicfoundation/hardhat-toolbox");

module.exports = {
  solidity: {
    version: "0.8.19",
    settings: {
      optimizer: { enabled: true, runs: 200 }
    }
  },
  networks: {
    // Local development node (default for testing)
    localhost: {
      url: "http://127.0.0.1:8545",
      // Hardhat auto-provides 20 accounts with 10000 ETH each
    },
    // Uncomment to deploy to Sepolia testnet (requires INFURA_KEY + PRIVATE_KEY)
    // sepolia: {
    //   url: `https://sepolia.infura.io/v3/${process.env.INFURA_KEY}`,
    //   accounts: [process.env.PRIVATE_KEY],
    // }
  }
};
